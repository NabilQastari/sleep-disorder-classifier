# Sleep Disorder Classifier

A comparative machine learning pipeline for multi-class sleep disorder screening (**None**, **Insomnia**, and **Sleep Apnea**) using physiological, demographic, and lifestyle indicators.

## Overview

Early screening of sleep disorders often relies on clinical polysomnography, which can be costly and time-consuming. This project evaluates interpretable machine learning and lightweight neural models on non-invasive lifestyle and physiological metrics to support rapid risk classification and feature-level insight.

## Dataset

- **Source:** Sleep Health and Lifestyle Dataset (Public Benchmark)
- **Target Classes:** `None`, `Insomnia`, `Sleep Apnea`
- **Key Features:**
  - Demographic: `Age`, `Gender`, `Occupation`
  - Lifestyle: `Sleep Duration`, `Quality of Sleep`, `Physical Activity Level`, `Stress Level`, `Daily Steps`
  - Physiological: `BMI Category`, `Blood Pressure` (split into Systolic & Diastolic), `Heart Rate`

## Modeling Pipeline

1. **Data Cleaning & Feature Engineering:** Duplicate audit, missing-label normalization (`None`), blood pressure parsing (`Systolic` / `Diastolic`), categorical encoding, and feature scaling (`StandardScaler`).
2. **Model Benchmarking & Testing:**
   - Logistic Regression (baseline linear model)
   - Random Forest Classifier (tree ensemble + feature importance)
   - Support Vector Machine (SVM)
   - Multi-Layer Perceptron (`MLPClassifier` neural network benchmark)
3. **Evaluation Metrics:** Accuracy, Macro/Weighted Precision, Recall, F1-Score, ROC-AUC, Stratified Cross-Validation, and Confusion Matrix analysis.

## Repository Structure

```text
sleep-disorder-classifier/
├── data/          # Public dataset files (CSV)
├── notebooks/     # Exploratory analysis and interactive experiments
├── src/           # Modular preprocessing, training, evaluation, and inference scripts
├── outputs/       # Saved charts, confusion matrices, and evaluation summaries
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
```
