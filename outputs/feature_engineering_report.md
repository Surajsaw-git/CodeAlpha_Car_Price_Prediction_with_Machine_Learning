# Feature Engineering Report

## Original Features
`name`, `year`, `selling_price`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`, `mileage`, `engine`, `max_power`, `seats`

## Engineered Features
`Brand`, `Model`, `Car_Age`, `mileage_kmpl`, `engine_cc`, `max_power_bhp`

## Removed Features
`name`, `year`, `mileage`, `engine`, `max_power`, `torque`

## Reasons for Transformations
- **Brand**: Extracted from 'name' first word to handle brand-level pricing variations.
- **Model**: Extracted from 'name' remaining words (highly granular, kept in dataset but omitted in baseline features to prevent overfitting).
- **Car_Age**: Computed as Current_Year - year, capturing depreciation directly.
- **mileage_kmpl**: Parsed float value from string (e.g. '23.4 kmpl') to feed numeric regressors.
- **engine_cc**: Parsed integer value from string (e.g. '1248 CC') to feed numeric regressors.
- **max_power_bhp**: Parsed float value from string (e.g. '74 bhp') to feed numeric regressors.
- **torque**: Dropped due to inconsistent parsing formats and highly noisy values.
- **year**: Replaced by Car_Age to avoid large magnitude linear coefficients.
