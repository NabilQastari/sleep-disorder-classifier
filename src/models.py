"""Model definitions and hyperparameter search spaces."""

from typing import Any, Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocess import build_preprocessor


def build_model_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    """Return baseline sklearn Pipelines for ML models and MLP benchmark."""
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            probability=True,
            random_state=random_state,
        ),
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=1000,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=random_state,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    "Logistic Regression": {
        "classifier__C": [0.1, 1.0, 5.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "classifier__n_estimators": [100, 200, 400],
        "classifier__max_depth": [None, 6, 10, 15],
        "classifier__min_samples_split": [2, 5],
        "classifier__class_weight": [None, "balanced"],
    },
    "SVM (RBF)": {
        "classifier__C": [0.5, 1.0, 5.0, 10.0],
        "classifier__gamma": ["scale", "auto", 0.05, 0.1],
        "classifier__class_weight": [None, "balanced"],
    },
    "MLP Neural Network": {
        "classifier__hidden_layer_sizes": [(64, 32), (128, 64), (64,)],
        "classifier__alpha": [0.0001, 0.001, 0.01],
        "classifier__learning_rate_init": [0.001, 0.005],
    },
}
