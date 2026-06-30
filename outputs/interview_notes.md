# Interview Notes — Car Price Prediction using Machine Learning
## 50 Questions & Answers

---

## Section 1: Problem Definition & Data Processing (Q1-Q15)

**Q1. What is the business problem this project aims to solve?**
> A: The used car market suffers from asymmetric information. Sellers want to maximize price, buyers want discounts, and dealerships need to quickly quote trade-in values. This project creates a standardized valuation model based on historical car sales to estimate a fair selling price.

**Q2. What features does the dataset contain?**
> A: Features include brand/model, manufacturing year, kilometers driven, fuel type (petrol, diesel, CNG, LPG), transmission (manual, automatic), owner history, fuel mileage (kmpl), engine size (CC), max power output (BHP), and seats.

**Q3. How did you download and validate the dataset?**
> A: We wrote `load_data.py` to download the CSV directly from a public URL using the `requests` library. The script validates that the downloaded file contains the required columns and falls back to secondary URLs or a synthetic generator in case of network issues.

**Q4. What is the target variable, and what was its distribution?**
> A: The target variable is `selling_price` in INR. It was highly right-skewed, meaning a large number of low-value cars and a long tail of high-value luxury cars.

**Q5. Why did you log-transform the target variable during training?**
> A: Log-transforming the right-skewed target variable stabilizes the residuals, prevents heteroscedasticity, and ensures that the model does not output negative prices. We transform back to the original scale using `expm1` for inference.

**Q6. How did you handle duplicate records in the dataset?**
> A: We detected and removed 1,202 exact duplicate records using pandas `.drop_duplicates()` in `load_data.py`. This prevents data leakage during train/test splits.

**Q7. How did you parse the string specifications (mileage, engine, power)?**
> A: We used regular expressions in Python to extract the numeric value and convert them to float or integer, dropping the unit labels (e.g. "23.4 kmpl" -> 23.4, "1248 CC" -> 1248, "74 bhp" -> 74.0).

**Q8. What missing values were present, and how were they imputed?**
> A: Mileage, engine capacity, power, and seats had missing values. We imputed these using brand-level medians (e.g., if a Maruti Swift has missing engine CC, it is filled with the median engine CC of Maruti cars), falling back to the global median if needed.

**Q9. Why did you impute using brand-level medians instead of global medians?**
> A: Because car specifications are highly brand-dependent. Imputing a missing engine size in a BMW using the median engine size of a Maruti (under 1200cc) would introduce significant bias.

**Q10. How did you handle outliers?**
> A: We used the IQR (Interquartile Range) method to detect extreme prices and mileage values. Outliers were clipped to the 99.5th percentile to keep regression models stable.

**Q11. What is the difference between a label encoder and a one-hot encoder?**
> A: Label encoder maps each category to an integer (0, 1, 2, ...), which can imply an incorrect ordinal relationship. One-hot encoder creates a binary dummy column for each category, which is safer for nominal variables.

**Q12. What encoding did you use for the categorical columns?**
> A: We One-Hot encoded `fuel`, `seller_type`, `transmission`, and `owner`. We dropped the first category (`drop='first'`) to prevent multicollinearity.

**Q13. How did you handle the high cardinality of the Brand column?**
> A: We grouped brands with less than 10 records into an 'Other' category before One-Hot encoding, reducing the feature space and preventing overfitting on rare brands.

**Q14. Why is scaling numerical features important for regression?**
> A: Distance driven (km_driven) has values up to 150,000, while seats are in range [2, 10]. Unscaled features would cause distance to dominate distance-based algorithms (like SVR) or bias gradient descents.

**Q15. Which scaling method did you use and why?**
> A: We used `StandardScaler` to standardize numerical features ($z = (x - \mu) / \sigma$), giving them a mean of 0 and a standard deviation of 1.

---

## Section 2: Model Training & Tuning (Q16-Q35)

**Q16. What algorithms did you train and compare?**
> A: We trained Linear Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor, Support Vector Regressor (SVR), and XGBoost Regressor.

**Q17. Which model performed the best and why?**
> A: Tuned Random Forest Regressor performed best ($R^2$ of 92.76%), closely followed by XGBoost (91.90%). Tree ensembles are effective at capturing non-linear interactions without requiring manual polynomial features.

**Q18. How did you evaluate the models?**
> A: We evaluated using MAE (Mean Absolute Error), MSE (Mean Squared Error), RMSE (Root Mean Squared Error), MAPE (Mean Absolute Percentage Error), Median Absolute Error, Explained Variance, and $R^2$ Score.

**Q19. What is the difference between MAE and RMSE?**
> A: MAE measures average absolute error magnitude, giving equal weight to all errors. RMSE squares errors before averaging, penalizing large errors/outliers more severely.

**Q20. What is $R^2$ score and how do you interpret it?**
> A: $R^2$ (Coefficient of Determination) represents the proportion of variance in the target variable that is predictable from the features. An $R^2$ of 0.92 means 92% of price variance is explained by the model.

**Q21. What is Adjusted $R^2$ and why is it preferred over standard $R^2$?**
> A: Standard $R^2$ always increases when new features are added, even if they are noise. Adjusted $R^2$ penalizes adding non-informative features: $1 - (1-R^2)(n-1)/(n-p-1)$.

**Q22. What is MAPE and why is it useful in a business context?**
> A: MAPE (Mean Absolute Percentage Error) measures error as a percentage of the actual value. In car sales, saying "our model has an average error of 17%" is more intuitive than "our model has an MAE of ₹70,000".

**Q23. What is Median Absolute Error?**
> A: The median of all absolute prediction errors. Unlike MAE, it is highly robust to extreme outliers and gives a better sense of a "typical" prediction error.

**Q24. What is Explained Variance Score?**
> A: It measures the proportion of target variance explained by the model, ignoring systematic bias (unlike $R^2$ which penalizes bias). They are identical if predictions are mean-centered.

**Q25. How did you perform hyperparameter tuning?**
> A: We ran `GridSearchCV` on the best model (Random Forest), testing parameter combinations for `n_estimators` (50, 100, 150) and `max_depth` (4, 6, 8) using 5-fold cross-validation.

**Q26. What parameters were selected by GridSearchCV?**
> A: The grid search selected `max_depth: 8` and `n_estimators: 150` for the Random Forest Regressor.

**Q27. Why is Cross-Validation important?**
> A: It evaluates model generalization by splitting the training dataset into $K$ folds, training on $K-1$, and validating on the remaining fold. This prevents overfitting to a single train/test split.

**Q28. What is the purpose of learning curves?**
> A: They plot train vs validation scores against training size. It helps diagnose whether the model suffers from high bias (underfitting, both curves converge at low scores) or high variance (overfitting, large gap between curves).

**Q29. What does the residual plot check?**
> A: It checks for homoscedasticity (uniform variance of errors). If residuals form a pattern (like a funnel), the model suffers from heteroscedasticity, violating linear assumptions.

**Q30. What is XGBoost and how does it differ from Random Forest?**
> A: Random Forest builds independent trees in parallel and averages their predictions (Bagging). XGBoost builds trees sequentially, where each new tree corrects the errors of the previous ones (Boosting).

**Q31. How did you save the trained model and preprocessing pipelines?**
> A: We used `joblib.dump()` to serialize the fitted estimators into `models/best_model.pkl` and `models/preprocessing_pipeline.pkl`.

**Q32. How do you prevent target leakage during scaling?**
> A: By fitting the scaler on the training partition only, and then applying `transform()` on both training and test partitions. Fitting on the entire dataset leaks test set statistics (mean, variance) into training.

**Q33. What feature engineering did you perform?**
> A: Derived `Car_Age` to capture depreciation, mapped rare brands to 'Other' to manage category dimensions, and extracted numeric attributes from strings (mileage, engine, power).

**Q34. Why did you drop the torque feature?**
> A: It had high format inconsistency (different units like Nm, kgm, different RPM markers) and had poor data quality, making cleaning high-cost and low-utility.

**Q35. What is SVR and why did it perform worse than tree ensembles?**
> A: Support Vector Regression finds a hyperplane in a high-dimensional space that fits the data within an epsilon-tube. It is sensitive to feature scaling and struggle to model non-linear category interactions without intensive kernel tuning.

---

## Section 3: Explainability, API, & Deployment (Q36-Q50)

**Q36. What is SHAP?**
> A: SHAP (SHapley Additive exPlanations) is a game-theoretic approach to explain individual predictions by calculating the contribution (Shapley value) of each feature to the final prediction.

**Q37. What does the SHAP summary plot show?**
> A: It ranks features by importance (overall SHAP magnitude) and plots individual instances showing whether high/low feature values increase or decrease the predicted price.

**Q38. According to SHAP, what was the most important feature?**
> A: Engine Max Power (`max_power_bhp`), where higher power strongly pushes prices up.

**Q39. What is FastAPI?**
> A: FastAPI is a modern, fast (high-performance) web framework for building APIs with Python based on standard Python type hints and Pydantic validation.

**Q40. What API endpoints did you expose in api.py?**
> A: `GET /` (health check/status), `POST /predict` (predict single vehicle price), and `POST /predict_batch` (predict multiple vehicle prices in one call).

**Q41. What is Pydantic and how is it used in the API?**
> A: Pydantic is a data validation library. In `api.py`, we define `CarInput` schemas with type constraints (e.g. year >= 1990) to automatically validate request payloads.

**Q42. How does the batch prediction utility work?**
> A: `batch_predict.py` takes a CSV input file, parses features, runs predictions on the dataset, and exports an output CSV file with a new `predicted_selling_price` column.

**Q43. What is Docker?**
> A: Docker is an open platform for developing, shipping, and running applications inside isolated packages called containers, which bundle code, runtime, and libraries.

**Q44. What does your Dockerfile do?**
> A: It uses a lightweight Python image, installs system libraries, installs python dependencies from `requirements.txt`, copies our codebase, and sets the entry point command to start the FastAPI server via Uvicorn.

**Q45. What is Docker Compose?**
> A: A tool for defining and running multi-container Docker applications. We use it to launch the FastAPI server and Streamlit dashboard together in a single command.

**Q46. How does your Streamlit dashboard work?**
> A: It provides an interactive web UI. Tab 1 displays EDA charts, Tab 2 is a prediction form that records logs in a table and exports history as CSV, and Tabs 3/4 show model evaluations.

**Q47. What is data drift?**
> A: A shift in the statistical distribution of model input features over time, causing model performance to degrade. We document this in the `data_drift_report.md`.

**Q48. How would you monitor data drift in production?**
> A: By logging API request inputs and comparing their distributions (e.g., average car age, price ranges) against the training baseline using statistical tests like Kolmogorov-Smirnov (KS).

**Q49. What are the key limitations of your model?**
> A: It is trained on Indian market data (2019-2021) and does not capture real-time inflation, fuel tax changes, or parts shortages. It also has higher prediction error for rare luxury cars.

**Q50. How would you deploy this project into production on cloud infrastructure?**
> A: Build the Docker image, push it to a container registry (AWS ECR or GCP Artifact Registry), and deploy it using serverless containers (AWS Fargate, GCP Cloud Run) fronted by an API Gateway.
