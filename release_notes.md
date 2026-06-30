# Release Notes

## Version 1.0.0 — June 2025

### Initial Release

**Project:** Car Price Prediction using Machine Learning
**Author:** Data Scientist & Machine Learning Engineer

---

### What's New

#### Core Features
- End-to-end Machine Learning pipeline for used car price prediction.
- Auto-downloader and cleaning utility (`src/load_data.py`).
- Performance comparison across 6 models (`Linear Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, `SVR`, `XGBoost`).
- Automated best model selection and hyperparameter tuning using `GridSearchCV`.
- Model explainability using **SHAP (SHapley Additive exPlanations)** with summary plots.
- Single-instance and batch prediction utilities (`src/predict.py` and `src/batch_predict.py`).
- Web API using **FastAPI** (`src/api.py`).
- Enhanced interactive **Streamlit dashboard** (`src/dashboard.py`) with prediction history, filters, and CSV export.
- Standalone interactive **Plotly dashboard** (`outputs/interactive_dashboard.html`).

#### Visualizations & Diagrams
- 20 publication-quality figures generated in `outputs/` including model comparisons, actual vs. predicted, residuals, and SHAP summary plots.
- Project workflow and system architecture diagrams.

#### Reports & Documentation
- Comprehensive PDF Report (8-12 pages) + Executive Poster PDF.
- 10-slide PowerPoint presentation (`docs/presentation.pptx`).
- 9 reports covering EDA, feature selection, feature engineering, data quality, error analysis, data drift, and business recommendations.
- Jupyter Notebook (`car_price_prediction.ipynb`) pre-executed top-to-bottom.
- Professional model card (`MODEL_CARD.md`).
- Containerized deployment files (`Dockerfile`, `docker-compose.yml`).
