# Demo Video Script — Car Price Prediction using Machine Learning

This script guides a 3-minute video demonstration of the project codebase, dashboards, and API service.

---

## Part 1: Introduction (0:00 – 0:30)
- **Visual**: Show the running Streamlit dashboard.
- **Audio**: "Welcome to the demonstration of our Car Price Prediction project. Pricing used cars accurately is a key business driver in the automotive aftermarket. We built an end-to-end Machine Learning pipeline that processes vehicle specs and predicts fair selling prices with an R-squared accuracy above 92%."

---

## Part 2: Codebase & Pipelines (0:30 – 1:30)
- **Visual**: Open VS Code showing `src/load_data.py` and `src/train.py`.
- **Audio**: "Here is our modular code structure. First, `load_data.py` automatically downloads the dataset, handles duplicate removal, and parses specification units such as 'kmpl', 'CC', and 'bhp' into clean numeric values. Next, `train.py` runs a baseline comparison across 6 models, automatically selects the best regressor (which was Random Forest), and tunes it using GridSearchCV hyperparameter search."
- **Visual**: Show `outputs/shap_summary_plot.png` or `screenshots/shap_summary.png`.
- **Audio**: "To make our model explainable, we integrated SHAP values. As you can see on the summary plot, engine max power has the strongest positive price contribution, while car age is the primary negative driver modeling vehicle depreciation."

---

## Part 3: FastAPI Prediction Service (1:30 – 2:15)
- **Visual**: Show browser at `http://localhost:8000/docs` (Swagger API UI).
- **Audio**: "For microservice integration, we deployed a FastAPI service inside `src/api.py`. It features a health endpoint and POST endpoints for single-instance and batch predictions, complete with schema validation using Pydantic."

---

## Part 4: Streamlit Dashboard Demo (2:15 – 3:00)
- **Visual**: Interact with the Streamlit app. Toggle brand filter, change slider values, and click Predict.
- **Audio**: "Finally, we built a user-friendly Streamlit dashboard. It has interactive Plotly histograms and bar charts for EDA. Under the prediction tab, users can enter custom parameters. Clicking predict calculates the price and a 95% confidence interval. Predictions are logged in memory and can be exported directly as a CSV file. Thank you for watching!"
