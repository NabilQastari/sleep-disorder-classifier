# Sleep Disorder Classifier

A comparative machine learning pipeline for multi-class sleep disorder screening (**None**, **Insomnia**, and **Sleep Apnea**) using physiological, demographic, and lifestyle indicators.

## Overview

Early screening of sleep disorders often relies on clinical polysomnography (PSG), which can be costly and time-consuming. This project evaluates interpretable machine learning and lightweight neural models on non-invasive lifestyle and physiological metrics to support rapid screening, feature-level insight, and web-ready inference.

## Dataset

- **Source:** Sleep Health and Lifestyle Dataset (`data/Sleep_health_and_lifestyle_dataset.csv`, 374 records, 13 columns)
- **Target Classes:** `None` (219), `Sleep Apnea` (78), `Insomnia` (77)
- **Key Features:**
  - Demographic: `Age`, `Gender`, `Occupation`
  - Lifestyle: `Sleep Duration`, `Quality of Sleep`, `Physical Activity Level`, `Stress Level`, `Daily Steps`
  - Physiological: `BMI Category` (`Normal Weight` normalized into `Normal`), `Blood Pressure` (parsed into `Systolic_BP` & `Diastolic_BP`), `Heart Rate`

## Modeling & Validation Pipeline

1. **Data Cleaning & Feature Engineering:** Drop `Person ID`, preserve literal `"None"` target labels, normalize `BMI Category`, split `Blood Pressure` into `Systolic_BP` and `Diastolic_BP`, and encode target classes (`0, 1, 2`).
2. **Leakage-Free Preprocessing:** Stratified 80/20 train-test split + `ColumnTransformer` (`StandardScaler` for numeric features, `OneHotEncoder` for categorical features).
3. **Model Benchmarking & Tuning (`--tune`):**
   - Logistic Regression
   - Random Forest Classifier
   - Gradient Boosting Classifier
   - Support Vector Machine (`SVC` with RBF kernel)
   - Multi-Layer Perceptron (`MLPClassifier` neural network benchmark)
4. **Robustness Checks:**
   - 5-Fold Stratified CV & **Repeated Stratified CV (5×5)**
   - **Duplicate Profile Sensitivity Audit:** Full dataset (`374` rows) vs deduplicated unique profiles (`132` rows)
   - **Feature Ablation Study:** Impact of removing feature groups on 5-Fold CV accuracy
5. **Inference & Web-Ready Contract (`src/predict.py`):** Provides `predict_patient()`, `run_demo_cases()`, and `get_web_form_schema()` for direct UI integration.

## Tuned Results (80/20 Stratified Split + GridSearchCV)

| Model | 5-Fold CV Acc | Repeated CV (5×5) Acc | Test Accuracy | Macro F1 | ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.9132 ± 0.0264** | 0.9091 ± 0.0254 | **0.9333** | **0.9009** | 0.9403 |
| **SVM (RBF)** | 0.9065 ± 0.0288 | 0.9110 ± 0.0282 | 0.9200 | 0.8891 | **0.9560** |
| **Logistic Regression** | 0.9097 ± 0.0136 | **0.9137 ± 0.0275** | 0.9067 | 0.8678 | 0.9528 |
| **Gradient Boosting** | **0.9132 ± 0.0242** | 0.9091 ± 0.0250 | 0.9067 | 0.8588 | 0.9463 |
| **MLP Neural Network** | 0.8931 ± 0.0246 | 0.8923 ± 0.0306 | 0.8667 | 0.8346 | 0.9486 |

## Repository Structure

```text
sleep-disorder-classifier/
├── data/
│   └── Sleep_health_and_lifestyle_dataset.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── outputs/
│   ├── ablation_study.csv / .png
│   ├── best_model.joblib
│   ├── confusion_matrices.png
│   ├── dedup_sensitivity.csv / .png
│   ├── demo_predictions.json
│   ├── eda_class_and_features.png
│   ├── eda_correlation_heatmap.png
│   ├── feature_importance.png
│   ├── metrics_summary.csv / .json
│   ├── model_comparison.png
│   └── pipeline_flowchart.png
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train_and_evaluate.py
├── app.py
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run tuned training, Repeated CV, ablation study, duplicate audit, and chart export
python src/train_and_evaluate.py --tune

# Run 5 preset patient screening scenarios & export demo_predictions.json
python src/predict.py

# Launch the interactive clinical screening web application
streamlit run app.py
```
