"""Inference helper and web-UI schema contract for Sleep Disorder Classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    CATEGORICAL_FEATURES,
    ID_TO_LABEL,
    NUMERIC_FEATURES,
    clean_dataset,
    load_raw_data,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "best_model.joblib"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Sleep_health_and_lifestyle_dataset.csv"

DEMO_PATIENTS: List[Dict[str, Any]] = [
    {
        "case_name": "Profil Sehat (Software Engineer Muda)",
        "Gender": "Male",
        "Age": 30,
        "Occupation": "Software Engineer",
        "Sleep Duration": 7.6,
        "Quality of Sleep": 8,
        "Physical Activity Level": 65,
        "Stress Level": 4,
        "BMI Category": "Normal",
        "Blood Pressure": "120/80",
        "Heart Rate": 68,
        "Daily Steps": 8500,
    },
    {
        "case_name": "Risiko Sleep Apnea (Perawat Overweight + Hipertensi)",
        "Gender": "Female",
        "Age": 45,
        "Occupation": "Nurse",
        "Sleep Duration": 5.9,
        "Quality of Sleep": 5,
        "Physical Activity Level": 40,
        "Stress Level": 8,
        "BMI Category": "Overweight",
        "Blood Pressure": "140/92",
        "Heart Rate": 82,
        "Daily Steps": 4800,
    },
    {
        "case_name": "Risiko Insomnia (Salesperson Stres Tinggi + Tidur Singkat)",
        "Gender": "Male",
        "Age": 43,
        "Occupation": "Salesperson",
        "Sleep Duration": 6.3,
        "Quality of Sleep": 6,
        "Physical Activity Level": 45,
        "Stress Level": 7,
        "BMI Category": "Overweight",
        "Blood Pressure": "130/85",
        "Heart Rate": 72,
        "Daily Steps": 6000,
    },
    {
        "case_name": "Risiko Insomnia (Guru Jam Tidur Pendek)",
        "Gender": "Female",
        "Age": 44,
        "Occupation": "Teacher",
        "Sleep Duration": 6.5,
        "Quality of Sleep": 6,
        "Physical Activity Level": 45,
        "Stress Level": 7,
        "BMI Category": "Overweight",
        "Blood Pressure": "135/90",
        "Heart Rate": 74,
        "Daily Steps": 5500,
    },
    {
        "case_name": "Profil Aktif Optimal (Dokter Gaya Hidup Seimbang)",
        "Gender": "Female",
        "Age": 34,
        "Occupation": "Doctor",
        "Sleep Duration": 7.8,
        "Quality of Sleep": 8,
        "Physical Activity Level": 75,
        "Stress Level": 4,
        "BMI Category": "Normal",
        "Blood Pressure": "118/76",
        "Heart Rate": 66,
        "Daily Steps": 9200,
    },
]


def _decode_label(raw_label: Any) -> str:
    if isinstance(raw_label, (int, np.integer)):
        return ID_TO_LABEL.get(int(raw_label), str(raw_label))
    return str(raw_label)


def get_web_form_schema(data_path: Path = DEFAULT_DATA_PATH) -> Dict[str, Any]:
    """Return categorical options and numeric bounds for building a Web UI."""
    clean_df = clean_dataset(load_raw_data(data_path))
    numeric_bounds = {}
    for col in NUMERIC_FEATURES:
        numeric_bounds[col] = {
            "min": float(clean_df[col].min()),
            "max": float(clean_df[col].max()),
            "default": float(clean_df[col].median()),
        }
    categorical_options = {
        col: sorted(clean_df[col].unique().tolist()) for col in CATEGORICAL_FEATURES
    }
    return {
        "numeric_bounds": numeric_bounds,
        "categorical_options": categorical_options,
        "target_classes": ["None", "Insomnia", "Sleep Apnea"],
    }


def predict_patient(
    patient_profile: Dict[str, Any],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """Predict sleep disorder class and class probabilities for one patient profile."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run src/train_and_evaluate.py first."
        )

    row = dict(patient_profile)
    if "Blood Pressure" in row and ("Systolic_BP" not in row or "Diastolic_BP" not in row):
        s_bp, d_bp = str(row.pop("Blood Pressure")).split("/")
        row["Systolic_BP"] = float(s_bp)
        row["Diastolic_BP"] = float(d_bp)

    if row.get("BMI Category") == "Normal Weight":
        row["BMI Category"] = "Normal"

    ordered_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    input_df = pd.DataFrame([{col: row[col] for col in ordered_cols}])

    model = joblib.load(model_path)
    prediction = _decode_label(model.predict(input_df)[0])
    probs = model.predict_proba(input_df)[0]
    prob_map = {
        _decode_label(cls): round(float(prob) * 100.0, 2)
        for cls, prob in zip(model.classes_, probs)
    }

    return {
        "predicted_class": prediction,
        "probabilities_pct": prob_map,
    }


def run_demo_cases(
    model_path: Path = DEFAULT_MODEL_PATH,
    save_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """Run all preset demo test cases and optionally save JSON output."""
    results = []
    for patient in DEMO_PATIENTS:
        case_name = patient["case_name"]
        payload = {k: v for k, v in patient.items() if k != "case_name"}
        pred = predict_patient(payload, model_path=model_path)
        results.append(
            {
                "case_name": case_name,
                "input": payload,
                "prediction": pred,
            }
        )
    if save_path is not None:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    demo_out = PROJECT_ROOT / "outputs" / "demo_predictions.json"
    results = run_demo_cases(save_path=demo_out)
    for item in results:
        print(f"=== {item['case_name']} ===")
        print(json.dumps(item["prediction"], indent=2))
