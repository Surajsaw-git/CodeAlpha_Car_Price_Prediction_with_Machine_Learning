🚀 **Car Price Prediction using Machine Learning — Complete Project**

Used car pricing is notoriously subjective. To solve this, I built an end-to-end Machine Learning pipeline that estimates a vehicle's fair market value using historical specifications.

---

📊 **Key Technical Achievements:**

✅ **Data Ingestion**: Programmed an automated pipeline (`src/load_data.py`) that downloads, cleans, and parses used car details, handles duplicate data, and imputes missing specifications using group-level medians.
✅ **Feature Engineering**: Engineered Continuous Car Age to capture depreciation curves, mapped rare brand names to manage cardinality, and log-transformed right-skewed prices for stable residual structures.
✅ **Model Comparison**: Fitted and evaluated 6 regression architectures: Linear Regression, Decision Trees, Random Forest, Gradient Boosting, SVR, and XGBoost.
✅ **Hyperparameter Tuning**: Run `GridSearchCV` on the best model, backed by 5-fold cross-validation.
✅ **Model Explainability**: Calculated SHAP values. SHAP summary charts reveal engine max power (max_power_bhp) as the strongest positive driver, and car age as the strongest negative driver.
✅ **Deployment Interfaces**: FastAPI microservice (`src/api.py`) with Pydantic validation, Streamlit dashboard (`src/dashboard.py`) with user input sliders and prediction log exports, and an interactive Plotly HTML dashboard.
✅ **Quality Standards**: Full logging, try/except error handling, modular code structures, unit testing, and Docker Compose configs.

---

📈 **Model Evaluation Results:**

- **Best Model**: Tuned **Random Forest Regressor** ($R^2$ of **92.76%** on unseen test splits).
- **Mean Absolute Error (MAE)**: ₹ 72,744 (representing an error of ~17% on average).
- **Explained Variance**: **92.76%**

---

💻 **Tech Stack:**
Python | scikit-learn | xgboost | shap | fastapi | streamlit | plotly | matplotlib | seaborn | reportlab

---

📁 **Project Deliverables:**
- 📁 Modular Python Scripts
- 📊 20 Visualizations & Diagrams
- 📄 8-Page PDF Report + PPT Slides + Executive Summary Poster
- 📓 Pre-Executed Jupyter Notebook
- 🤖 serialized model & preprocessor pickles
- 🐋 Docker container files

The project codebase is fully documented and structured for production deployment.

🔗 Check out the project: [GitHub Repository Link]

#MachineLearning #Python #DataScience #DataAnalysis #FastAPI #Streamlit #SHAP #RandomForest #XGBoost #Regression #DataVisualization #Docker #SoftwareArchitecture #OpenSource
