# Sleep Disorder Classifier

A comparative machine learning pipeline for multi-class sleep disorder screening (**None**, **Insomnia**, and **Sleep Apnea**) using physiological, demographic, and lifestyle indicators.

## Overview

Early screening of sleep disorders often relies on clinical polysomnography, which can be costly and time-consuming. This project evaluates interpretable machine learning and lightweight neural models on non-invasive lifestyle and physiological metrics to support rapid risk classification and feature-level insight.

## Dataset

- **Source:** Sleep Health and Lifestyle Dataset (`data/Sleep_health_and_lifestyle_dataset.csv`, 374 records, 13 columns)
- **Target Classes:** `None` (219), `Sleep Apnea` (78), `Insomnia` (77)
- **Key Features:**
  - Demographic: `Age`, `Gender`, `Occupation`
  - Lifestyle: `Sleep Duration`, `Quality of Sleep`, `Physical Activity Level`, `Stress Level`, `Daily Steps`
  - Physiological: `BMI Category` (`Normal Weight` normalized into `Normal`), `Blood Pressure` (parsed into `Systolic_BP` & `Diastolic_BP`), `Heart Rate`

## Modeling Pipeline

1. **Data Cleaning & Feature Engineering:** Drop identifier (`Person ID`), preserve literal `"None"` target labels, normalize `BMI Category`, split `Blood Pressure` into `Systolic_BP` and `Diastolic_BP`.
2. **Leakage-Free Preprocessing:** Stratified 80/20 train-test split + `ColumnTransformer` (`StandardScaler` for numeric features, `OneHotEncoder` for categorical features).
3. **Model Benchmarking & Testing:**
   - Logistic Regression (baseline linear model)
   - Random Forest Classifier (tree ensemble + feature importance)
   - Support Vector Machine (`SVC` with RBF kernel)
   - Multi-Layer Perceptron (`MLPClassifier` neural network benchmark)
4. **Evaluation Metrics:** 5-Fold Stratified Cross-Validation, Test Accuracy, Macro Precision/Recall/F1, Weighted F1, ROC-AUC (OvR), Confusion Matrix, and Feature Importance.

## Baseline Results (80/20 Stratified Split)

| Model | CV Accuracy (5-Fold) | Test Accuracy | Macro F1 | ROC-AUC (OvR) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.8897 ± 0.0307 | **0.9333** | **0.9009** | 0.9405 |
| **SVM (RBF)** | 0.8997 ± 0.0146 | 0.9067 | 0.8675 | **0.9575** |
| **Logistic Regression** | **0.9063 ± 0.0135** | 0.8933 | 0.8663 | 0.9490 |
| **MLP Neural Network** | 0.8563 ± 0.0399 | 0.8800 | 0.8437 | 0.9045 |

## Repository Structure

```text
sleep-disorder-classifier/
├── data/
│   └── Sleep_health_and_lifestyle_dataset.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── outputs/
│   ├── best_model.joblib
│   ├── confusion_matrices.png
│   ├── eda_class_and_features.png
│   ├── eda_correlation_heatmap.png
│   ├── feature_importance.png
│   ├── metrics_summary.csv
│   ├── metrics_summary.json
│   ├── model_comparison.png
│   └── pipeline_flowchart.png
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train_and_evaluate.py
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run baseline training, evaluation, and chart export
python src/train_and_evaluate.py

# Run full GridSearchCV hyperparameter tuning + 5-Fold CV (for testing machine)
python src/train_and_evaluate.py --tune

# Run single-patient screening demo
python src/predict.py
```
