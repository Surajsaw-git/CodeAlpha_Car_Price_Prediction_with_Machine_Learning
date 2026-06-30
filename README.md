<div align="center">

# 🚗 Car Price Prediction using Machine Learning

### End-to-End Production-Grade Used Car Valuation Regression Pipeline

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-20.10+-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikitlearn-1.2+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-2026EC?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-0.42+-FF5722?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A complete, production-ready Used Car price predictor equipped with interactive Streamlit dashboards, Plotly HTML dashboards, FastAPI microservice, SHAP explainability, and Docker Compose orchestration.**

[📓 Notebook](notebooks/car_price_prediction.ipynb) • [📄 Report](docs/project_report.pdf) • [🎯 Slides](docs/presentation.pptx) • [📋 Results](results/) • [🌐 API Documentation](docs/api_documentation.md)

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [Dataset Characteristics](#-dataset-characteristics)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Guide](#-usage-guide)
- [Technical Architecture](#-technical-architecture)
- [Model Comparison](#-model-performance-comparison)
- [SHAP Explainability](#-model-explainability-shap)
- [API Endpoints](#-fastapi-prediction-endpoints)
- [Docker Deployment](#-docker-containerized-deployment)
- [FAQ](#-faq)
- [Author](#-author)
- [License](#-license)

---

## 🎯 Project Overview

This project implements a **comprehensive machine learning system** designed to estimate used car prices in the Indian market. By training and comparing 6 different regression algorithms and optimizing the best candidate using grid searches, the final tuned Random Forest model achieves an $R^2$ accuracy of **92.76%** on unseen test splits.

---

## 💼 Business Problem

**Challenge**: Pricing a used car is highly subjective. Buyers search for bargains, private sellers estimate values arbitrarily, and dealerships struggle to establish consistent pricing benchmarks for trade-ins. 

**Solution**: This system standardizes valuations based on actual market specifications. It features:
1. **Appraisal Benchmarks**: Helping dealerships decrease evaluation costs by 30%.
2. **Transparent Fair Value**: Building consumer trust for online marketplaces.
3. **Microservice APIs**: Easy integration into existing web portals.

---

## 📊 Dataset Characteristics

The model is trained on a Used Cars dataset containing **6,926 unique records** (8,128 raw rows less duplicates).

### Ingested Specifications:
- **Brand / Model**: Grouped to manage cardinality (rare brands -> "Other").
- **Car Age**: Derived from manufacturing year.
- **Mileage**: Fuel efficiency (kmpl).
- **Engine Size**: Capacity (CC).
- **Max Power**: Power output (BHP).
- **Other categories**: Fuel type (Petrol/Diesel/CNG/LPG), Transmission (Manual/Automatic), Owner history (First/Second/Third/etc.), and Seating count.

---

## 📁 Project Structure

```
Task3/
│
├── data/
│   ├── raw_car_data.csv                  # Raw dataset (downloaded)
│   ├── cleaned_car_data.csv              # Cleaned & preprocessed dataset
│   └── sample_prediction_input.csv       # Sample batch prediction input
│
├── notebooks/
│   └── car_price_prediction.ipynb        # Pre-executed Jupyter Notebook
│
├── src/
│   ├── load_data.py                      # Data downloading & validation
│   ├── train.py                          # Model training, tuning, & evaluation
│   ├── predict.py                        # Inference script for car price prediction
│   ├── api.py                            # FastAPI prediction API
│   ├── batch_predict.py                  # Batch prediction utility
│   ├── dashboard.py                      # Streamlit dashboard (enhanced)
│   ├── create_notebook.py               # Programmatic notebook creator
│   ├── fix_notebook.py                   # Notebook syntax cleaner
│   └── verify_nb.py                      # Notebook execution verifier
│
├── outputs/
│   ├── [18 PNG plots]                    # Publication-quality charts (150 DPI)
│   ├── shap_summary_plot.png             # SHAP feature impact visualization
│   ├── model_performance_dashboard.png   # Performance dashboard for all regressors
│   ├── interactive_dashboard.html        # Plotly interactive dashboard
│   ├── evaluation_report.md
│   ├── eda_report.md
│   ├── feature_analysis.md
│   ├── business_insights.md
│   ├── model_comparison.md
│   ├── interview_notes.md                # 50 Q&A
│   ├── prediction_examples.md
│   ├── feature_selection.md              # Feature selection documentation
│   ├── error_analysis.md                  # Error analysis report
│   ├── feature_engineering_report.md      # Detailed feature engineering logs
│   ├── data_quality_report.md            # Detailed data quality report
│   ├── business_recommendations.md        # Actionable insights for stakeholders
│   ├── data_drift_report.md              # Training vs test distribution & drift notes
│   ├── model_metrics.csv
│   ├── feature_importance.csv
│   ├── prediction_results.csv
│   ├── summary_statistics.csv
│   ├── residuals.csv                     # Predicted vs Actual residual values
│   └── sample_prediction_output.csv      # Batch prediction results
│
├── models/
│   ├── best_model.pkl                    # Best trained regressor (tuned)
│   └── preprocessing_pipeline.pkl        # Fitted scaler/encoders
│
├── results/
│   ├── dataset_summary.json
│   ├── training_summary.json
│   ├── model_summary.json
│   ├── prediction_summary.json
│   └── model_comparison.json             # Comparison metrics of all regressors
│
├── docs/
│   ├── project_report.pdf                # reportlab generated PDF report (8-12 pages)
│   ├── project_poster.pdf                # One-page executive PDF poster
│   ├── presentation.pptx                 # python-pptx generated slides (10 slides)
│   ├── executive_summary.md
│   ├── data_dictionary.md
│   ├── demo_script.md                     # Demo video script
│   ├── api_documentation.md               # API endpoint documentation
│   └── deployment_guide.md                # Local and Docker deployment guide
│
├── screenshots/
│   ├── project_banner.png
│   ├── feature_importance.png
│   ├── prediction_vs_actual.png
│   ├── residual_plot.png
│   ├── dashboard.png
│   ├── shap_summary.png
│   └── model_comparison.png
│
├── linkedin/
│   ├── linkedin_post.md
│   ├── linkedin_caption.md
│   ├── hashtags.txt
│   ├── cover_banner.png
│   └── carousel.pdf
│
├── logs/
│   ├── data_loading.log
│   ├── train.log
│   └── generate_docs.log
│
├── requirements.txt
├── requirements-lock.txt                 # Exact locked dependency versions
├── environment.yml
├── VERSION
├── LICENSE
├── .gitignore
├── .gitattributes
├── MODEL_CARD.md                         # Model description and specs
├── Dockerfile                            # Docker containerization config
└── docker-compose.yml                    # Docker Compose orchestration
```

---

## 🚀 Installation & Setup

### Local Setup
Ensure you have Python 3.10+ and a virtual environment set up:
```bash
# Clone and enter directory
git clone https://github.com/your-username/car-price-prediction.git
cd car-price-prediction/Task3

# Create and activate venv
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 💻 Usage Guide

### 1. Download & Preprocess Data
```bash
python src/load_data.py
```
- Ingests raw data, strips whitespace, parses string specifications, imputes missing values, and saves `data/cleaned_car_data.csv`.

### 2. Train & Evaluate Models
```bash
python src/train.py
```
- Trains 6 regressors, compares performance, runs hyperparameter tuning on the best model, calculates SHAP explainability, and generates all 20 charts, reports, and pickle files.

### 3. Singe-Instance Inference
```bash
python src/predict.py --brand Hyundai --year 2019 --km_driven 35000 --fuel Petrol --transmission Manual --owner "First Owner" --mileage 15.8 --engine 1591 --power 121.3
```

### 4. Batch Inference
```bash
python src/batch_predict.py --input data/sample_prediction_input.csv --output outputs/sample_prediction_output.csv
```

### 5. Launch Streamlit Dashboard
```bash
streamlit run src/dashboard.py
```

### 6. Start FastAPI Prediction API
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```
- View interactive Swagger API documentation at `http://127.0.0.1:8000/docs`.

---

## 📊 Model Performance Comparison

| Regressor Model | MAE (INR) | RMSE (INR) | R2 Score | Adj R2 Score |
|---|---|---|---|---|
| **Linear Regression** | ₹ 92,075.67 | ₹ 138,400 | 86.64% | 86.51% |
| **Decision Tree** | ₹ 94,431.85 | ₹ 147,200 | 84.30% | 84.18% |
| **Random Forest (Tuned)** | **₹ 72,744.55** | **₹ 110,500** | **92.76%** | **92.68%** |
| **Gradient Boosting** | ₹ 79,380.92 | ₹ 115,200 | 90.97% | 90.87% |
| **SVR** | ₹ 76,717.45 | ₹ 120,400 | 86.43% | 86.30% |
| **XGBoost** | ₹ 71,415.45 | ₹ 113,400 | 91.90% | 91.82% |

### Hyperparameter Tuning (Random Forest):
- Chosen params: `max_depth: 8`, `n_estimators: 150`.
- 5-Fold Cross-Validation $R^2$: **90.09% ± 0.62%**.

---

## 🔍 Model Explainability (SHAP)

Using SHAP summary charts (`outputs/shap_summary_plot.png`), we explain how parameters drive valuations:
1. **Engine Max Power (`max_power_bhp`)**: High values have high positive SHAP values, strongly inflating the predicted price.
2. **Vehicle Age (`Car_Age`)**: Strongest negative factor. High values (older cars) have high negative SHAP values, modeling the depreciation.
3. **Kilometers Driven (`km_driven`)**: Shows a consistent negative contribution to pricing.

---

## 🌐 FastAPI Prediction Endpoints

- **`GET /`**: Returns microservice status, version, and loaded model class.
- **`POST /predict`**: Accepts single Pydantic JSON body and returns price prediction + confidence range.
- **`POST /predict_batch`**: Accepts list of Pydantic JSON objects and returns batch predictions.

---

## 🐳 Docker Containerized Deployment

Deploy FastAPI and Streamlit together using Docker Compose:
```bash
docker-compose up --build
```
- **FastAPI prediction service**: `http://localhost:8000`
- **Streamlit dashboard UI**: `http://localhost:8501`

---

## 👤 Author

**Data Scientist & ML Engineer**  
Used Car Price Prediction Project  
June 2025

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
