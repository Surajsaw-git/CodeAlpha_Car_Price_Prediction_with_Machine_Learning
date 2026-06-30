# Data Quality Report

This report documents the quality and cleaning metrics of the used cars dataset.

### Quality Summary Table
| Dimension | Status | Value | Details |
|---|---|---|---|
| Missing Values | ✅ Cleared | 0 | All missing values filled using brand-level/overall median |
| Duplicate Rows | ✅ Removed | 0 | Duplicates removed to prevent model training leakage |
| Target Range | ✅ Validated | [29,999, 10,000,000] | Valid range of selling price |
| Mileage Range | ✅ Validated | [0.00, 42.00] | Cleaned and parsed numeric values |
| Engine Capacity | ✅ Validated | [624 CC, 3604 CC] | Cleaned and parsed numeric values |
| Outlier Strategy | ✅ IQR Clipped | Yes | Values checked and clipped at extreme boundaries |
