# Data Dictionary — Car Price Prediction using Machine Learning

This document describes the attributes present in the used cars dataset.

---

## Original Features

| Column | Data Type | Description | Example |
|---|---|---|---|
| `name` | String | The full name of the used car, including brand, model, and trim. | `Maruti Swift LDI` |
| `year` | Integer | The year the car was manufactured. | `2017` |
| `selling_price` | Integer | The price at which the owner is selling the car (Target Variable). | `450000` |
| `km_driven` | Integer | The total distance the car has been driven in kilometers. | `60000` |
| `fuel` | String | The fuel type of the car. | `Petrol`, `Diesel`, `CNG`, `LPG` |
| `seller_type` | String | Type of seller listing the car. | `Individual`, `Dealer`, `Trustmark Dealer` |
| `transmission` | String | Transmission system of the car. | `Manual`, `Automatic` |
| `owner` | String | Previous owners count classification. | `First Owner`, `Second Owner`, `Third Owner` |
| `mileage` | String | Fuel efficiency of the car (with units). | `28.4 kmpl` or `26.83 km/kg` |
| `engine` | String | Engine displacement (with unit). | `1248 CC` |
| `max_power` | String | Maximum power output (with unit). | `74 bhp` |
| `torque` | String | Torque specifications (RPM-dependent). | `190Nm@ 2000rpm` |
| `seats` | Float | Number of seats in the car. | `5.0` |

---

## Engineered Features

| Feature | Data Type | Source/Derivation | Purpose |
|---|---|---|---|
| `Brand` | String | First token of `name` | Grouping records by manufacturer |
| `Model` | String | Remaining tokens of `name` | Secondary grouping and granularity |
| `Car_Age` | Integer | `Current_Year - year` | Depreciation curve inputs |
| `mileage_kmpl` | Float | Extracted float from `mileage` | Numeric value for modeling |
| `engine_cc` | Float | Extracted float from `engine` | Numeric value for modeling |
| `max_power_bhp` | Float | Extracted float from `max_power` | Numeric value for modeling |
