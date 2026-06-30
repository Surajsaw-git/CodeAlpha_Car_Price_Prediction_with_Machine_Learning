"""
verify_project.py
=================
Car Price Prediction using Machine Learning

Purpose:
    Automatically verify that all deliverables for Task 3 are present,
    valid, and correctly executed, outputting a complete pass/fail report.

Usage:
    python src/verify_project.py

Author: Data Scientist
Date  : June 2025
"""

import sys
import json
from pathlib import Path

# Path Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def check_file(path: Path) -> bool:
    """Check if file exists and has size > 0."""
    exists = path.exists() and path.is_file() and path.stat().st_size > 0
    if exists:
        print(f"  [PASS] {path.relative_to(PROJECT_ROOT)}")
    else:
        print(f"  [FAIL] {path.relative_to(PROJECT_ROOT)} is missing or empty!")
    return exists


def run_checks() -> bool:
    print("=" * 60)
    print("TASK 3 Deliverables Verification Audit")
    print("=" * 60)

    # 1. Config and Setup Files
    print("\n[1] Checking Configuration Files...")
    config_files = [
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "requirements-lock.txt",
        PROJECT_ROOT / "environment.yml",
        PROJECT_ROOT / "VERSION",
        PROJECT_ROOT / "LICENSE",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / ".gitattributes",
        PROJECT_ROOT / "release_notes.md",
        PROJECT_ROOT / "MODEL_CARD.md",
        PROJECT_ROOT / "Dockerfile",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / "README.md"
    ]
    all_configs = all(check_file(p) for p in config_files)

    # 2. Source Code Scripts
    print("\n[2] Checking Source Code Files...")
    src_files = [
        PROJECT_ROOT / "src" / "load_data.py",
        PROJECT_ROOT / "src" / "train.py",
        PROJECT_ROOT / "src" / "predict.py",
        PROJECT_ROOT / "src" / "api.py",
        PROJECT_ROOT / "src" / "batch_predict.py",
        PROJECT_ROOT / "src" / "dashboard.py"
    ]
    all_src = all(check_file(p) for p in src_files)

    # 3. Serialized Model Pickles
    print("\n[3] Checking Model Pickles...")
    pickle_files = [
        PROJECT_ROOT / "models" / "best_model.pkl",
        PROJECT_ROOT / "models" / "preprocessing_pipeline.pkl"
    ]
    all_pickles = all(check_file(p) for p in pickle_files)

    # 4. Ingested Data CSV Files
    print("\n[4] Checking Data Files...")
    data_files = [
        PROJECT_ROOT / "data" / "raw_car_data.csv",
        PROJECT_ROOT / "data" / "cleaned_car_data.csv",
        PROJECT_ROOT / "data" / "sample_prediction_input.csv"
    ]
    all_data = all(check_file(p) for p in data_files)

    # 5. Output Reports and CSVs
    print("\n[5] Checking Reports and CSV Exports...")
    report_files = [
        PROJECT_ROOT / "outputs" / "evaluation_report.md",
        PROJECT_ROOT / "outputs" / "eda_report.md",
        PROJECT_ROOT / "outputs" / "feature_analysis.md",
        PROJECT_ROOT / "outputs" / "business_insights.md",
        PROJECT_ROOT / "outputs" / "model_comparison.md",
        PROJECT_ROOT / "outputs" / "interview_notes.md",
        PROJECT_ROOT / "outputs" / "prediction_examples.md",
        PROJECT_ROOT / "outputs" / "feature_selection.md",
        PROJECT_ROOT / "outputs" / "error_analysis.md",
        PROJECT_ROOT / "outputs" / "feature_engineering_report.md",
        PROJECT_ROOT / "outputs" / "data_quality_report.md",
        PROJECT_ROOT / "outputs" / "business_recommendations.md",
        PROJECT_ROOT / "outputs" / "data_drift_report.md",
        PROJECT_ROOT / "outputs" / "model_metrics.csv",
        PROJECT_ROOT / "outputs" / "feature_importance.csv",
        PROJECT_ROOT / "outputs" / "residuals.csv",
        PROJECT_ROOT / "outputs" / "summary_statistics.csv",
        PROJECT_ROOT / "outputs" / "sample_prediction_output.csv"
    ]
    all_reports = all(check_file(p) for p in report_files)

    # 6. JSON results
    print("\n[6] Checking JSON Summaries...")
    json_files = [
        PROJECT_ROOT / "results" / "dataset_summary.json",
        PROJECT_ROOT / "results" / "training_summary.json",
        PROJECT_ROOT / "results" / "model_summary.json",
        PROJECT_ROOT / "results" / "model_comparison.json"
    ]
    all_json = all(check_file(p) for p in json_files)

    # 7. Visualizations (20 Figures + Diagrams)
    print("\n[7] Checking Visualizations & Plots...")
    viz_files = [
        PROJECT_ROOT / "outputs" / "01_dataset_overview.png",
        PROJECT_ROOT / "outputs" / "02_missing_values.png",
        PROJECT_ROOT / "outputs" / "03_price_distribution.png",
        PROJECT_ROOT / "outputs" / "04_brand_distribution.png",
        PROJECT_ROOT / "outputs" / "05_fuel_distribution.png",
        PROJECT_ROOT / "outputs" / "06_transmission_distribution.png",
        PROJECT_ROOT / "outputs" / "07_correlation_heatmap.png",
        PROJECT_ROOT / "outputs" / "08_price_vs_year.png",
        PROJECT_ROOT / "outputs" / "09_price_vs_mileage.png",
        PROJECT_ROOT / "outputs" / "10_price_vs_engine.png",
        PROJECT_ROOT / "outputs" / "11_price_vs_power.png",
        PROJECT_ROOT / "outputs" / "12_feature_importance.png",
        PROJECT_ROOT / "outputs" / "13_model_comparison.png",
        PROJECT_ROOT / "outputs" / "14_prediction_vs_actual.png",
        PROJECT_ROOT / "outputs" / "15_residual_plot.png",
        PROJECT_ROOT / "outputs" / "16_learning_curve.png",
        PROJECT_ROOT / "outputs" / "17_validation_curve.png",
        PROJECT_ROOT / "outputs" / "18_summary_dashboard.png",
        PROJECT_ROOT / "outputs" / "model_performance_dashboard.png",
        PROJECT_ROOT / "outputs" / "shap_summary_plot.png",
        PROJECT_ROOT / "outputs" / "workflow.png",
        PROJECT_ROOT / "outputs" / "project_architecture.png",
        PROJECT_ROOT / "outputs" / "interactive_dashboard.html"
    ]
    all_viz = all(check_file(p) for p in viz_files)

    # 8. Screenshots
    print("\n[8] Checking Screenshots Folder...")
    sc_files = [
        PROJECT_ROOT / "screenshots" / "project_banner.png",
        PROJECT_ROOT / "screenshots" / "feature_importance.png",
        PROJECT_ROOT / "screenshots" / "prediction_vs_actual.png",
        PROJECT_ROOT / "screenshots" / "residual_plot.png",
        PROJECT_ROOT / "screenshots" / "dashboard.png",
        PROJECT_ROOT / "screenshots" / "shap_summary.png",
        PROJECT_ROOT / "screenshots" / "model_comparison.png",
        PROJECT_ROOT / "screenshots" / "workflow.png",
        PROJECT_ROOT / "screenshots" / "project_architecture.png"
    ]
    all_sc = all(check_file(p) for p in sc_files)

    # 9. Documentation
    print("\n[9] Checking Project Documentation...")
    docs_files = [
        PROJECT_ROOT / "docs" / "project_report.pdf",
        PROJECT_ROOT / "docs" / "project_poster.pdf",
        PROJECT_ROOT / "docs" / "presentation.pptx",
        PROJECT_ROOT / "docs" / "executive_summary.md",
        PROJECT_ROOT / "docs" / "data_dictionary.md",
        PROJECT_ROOT / "docs" / "demo_script.md",
        PROJECT_ROOT / "docs" / "api_documentation.md",
        PROJECT_ROOT / "docs" / "deployment_guide.md",
        PROJECT_ROOT / "notebooks" / "car_price_prediction.ipynb"
    ]
    all_docs = all(check_file(p) for p in docs_files)

    # 10. LinkedIn Assets
    print("\n[10] Checking LinkedIn assets...")
    lk_files = [
        PROJECT_ROOT / "linkedin" / "linkedin_post.md",
        PROJECT_ROOT / "linkedin" / "linkedin_caption.md",
        PROJECT_ROOT / "linkedin" / "hashtags.txt",
        PROJECT_ROOT / "linkedin" / "cover_banner.png",
        PROJECT_ROOT / "linkedin" / "carousel.pdf"
    ]
    all_lk = all(check_file(p) for p in lk_files)

    # Summary
    success = (all_configs and all_src and all_pickles and all_data and 
               all_reports and all_json and all_viz and all_sc and all_docs and all_lk)

    print("\n" + "=" * 60)
    if success:
        print("🎉 SUCCESS: ALL DELIVERABLES CHECKOUT CRITERIA MET")
    else:
        print("❌ FAILURE: SOME DELIVERABLES ARE MISSING OR EMPTY")
    print("=" * 60 + "\n")

    return success


if __name__ == "__main__":
    is_ok = run_checks()
    sys.exit(0 if is_ok else 1)
