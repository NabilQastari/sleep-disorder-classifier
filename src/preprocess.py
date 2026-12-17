"""Data loading, cleaning, and preprocessing pipeline builders."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Sleep Disorder"
CLASS_ORDER = ["None", "Insomnia", "Sleep Apnea"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(CLASS_ORDER)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(CLASS_ORDER)}

NUMERIC_FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart Rate",
    "Daily Steps",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category",
]


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load dataset while preserving literal 'None' labels as valid class strings."""
    df = pd.read_csv(csv_path, keep_default_na=False)
    df[TARGET_COL] = df[TARGET_COL].replace({"": "None", "nan": "None", "NaN": "None"})
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw columns, standardize BMI labels, and parse blood pressure."""
    cleaned = df.copy()

    if "Person ID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Person ID"])

    if "BMI Category" in cleaned.columns:
        cleaned["BMI Category"] = cleaned["BMI Category"].replace(
            {"Normal Weight": "Normal"}
        )

    if "Blood Pressure" in cleaned.columns:
        bp_split = cleaned["Blood Pressure"].astype(str).str.split("/", expand=True)
        cleaned["Systolic_BP"] = pd.to_numeric(bp_split[0], errors="raise")
        cleaned["Diastolic_BP"] = pd.to_numeric(bp_split[1], errors="raise")
        cleaned = cleaned.drop(columns=["Blood Pressure"])

    return cleaned


def split_features_target(
    df_clean: pd.DataFrame, encode_target: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target vector y (encoded to 0..N-1 by default)."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df_clean[feature_cols].copy()
    y = df_clean[TARGET_COL].copy()
    if encode_target:
        y = y.map(LABEL_TO_ID).astype(int)
    return X, y


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Create leakage-free preprocessing ColumnTransformer."""
    num_cols = NUMERIC_FEATURES if numeric_features is None else numeric_features
    cat_cols = CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train-test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
