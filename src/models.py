"""Model definitions and hyperparameter search spaces."""

from typing import Any, Dict, List, Optional

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocess import build_preprocessor


def build_model_pipelines(
    random_state: int = 42,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> Dict[str, Pipeline]:
    """Return sklearn Pipelines for 4 classic ML models + 1 MLP neural benchmark."""
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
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
                (
                    "preprocessor",
                    build_preprocessor(
                        numeric_features=numeric_features,
                        categorical_features=categorical_features,
                    ),
                ),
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
        "classifier__max_depth": [None, 6, 10],
        "classifier__min_samples_split": [2, 5],
        "classifier__class_weight": [None, "balanced"],
    },
    "Gradient Boosting": {
        "classifier__n_estimators": [100, 150, 250],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__max_depth": [2, 3, 4],
        "classifier__subsample": [0.8, 1.0],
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
