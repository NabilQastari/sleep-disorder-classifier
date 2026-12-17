"""End-to-end training, tuning, ablation, duplicate-audit, and visualization pipeline."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import PARAM_GRIDS, build_model_pipelines
from src.preprocess import (
    CATEGORICAL_FEATURES,
    CLASS_ORDER,
    LABEL_TO_ID,
    NUMERIC_FEATURES,
    clean_dataset,
    get_train_test_split,
    load_raw_data,
    split_features_target,
)

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="notebook")

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Sleep_health_and_lifestyle_dataset.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def generate_eda_plots(df_clean: pd.DataFrame, output_dir: Path) -> None:
    """Create EDA summary charts and numeric correlation heatmap."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    order = [c for c in CLASS_ORDER if c in df_clean["Sleep Disorder"].unique()]
    palette = {"None": "#4C78A8", "Insomnia": "#F58518", "Sleep Apnea": "#E45756"}

    # 1. Class distribution
    ax = axes[0, 0]
    sns.countplot(
        data=df_clean,
        x="Sleep Disorder",
        order=order,
        hue="Sleep Disorder",
        palette=palette,
        legend=False,
        ax=ax,
    )
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, df_clean["Sleep Disorder"].value_counts().max() * 1.14)
    ax.set_title("Distribusi Kelas Target (Sleep Disorder)", fontweight="bold")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Sampel")

    # 2. Stress Level vs Sleep Disorder
    ax = axes[0, 1]
    sns.boxplot(
        data=df_clean,
        x="Sleep Disorder",
        y="Stress Level",
        order=order,
        hue="Sleep Disorder",
        palette=palette,
        legend=False,
        ax=ax,
    )
    ax.set_title("Tingkat Stres per Kategori Gangguan Tidur", fontweight="bold")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Stress Level (1–10)")

    # 3. Sleep Duration vs Sleep Disorder
    ax = axes[1, 0]
    sns.boxplot(
        data=df_clean,
        x="Sleep Disorder",
        y="Sleep Duration",
        order=order,
        hue="Sleep Disorder",
        palette=palette,
        legend=False,
        ax=ax,
    )
    ax.set_title("Durasi Tidur per Kategori Gangguan Tidur", fontweight="bold")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Sleep Duration (Jam)")

    # 4. BMI Category vs Sleep Disorder
    ax = axes[1, 1]
    bmi_order = ["Normal", "Overweight", "Obese"]
    bmi_order = [b for b in bmi_order if b in df_clean["BMI Category"].unique()]
    sns.countplot(
        data=df_clean,
        x="BMI Category",
        order=bmi_order,
        hue="Sleep Disorder",
        hue_order=order,
        palette=palette,
        ax=ax,
    )
    ax.set_ylim(0, df_clean.groupby(["BMI Category", "Sleep Disorder"]).size().max() * 1.14)
    ax.set_title("Sebaran Gangguan Tidur Berdasarkan Kategori BMI", fontweight="bold")
    ax.set_xlabel("Kategori BMI")
    ax.set_ylabel("Jumlah Sampel")
    ax.legend(title="Sleep Disorder", frameon=True)

    plt.tight_layout()
    fig.savefig(output_dir / "eda_class_and_features.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Numeric correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 7.5))
    corr = df_clean[NUMERIC_FEATURES].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Matriks Korelasi Fitur Numerik", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_dir / "eda_correlation_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_flowchart(output_dir: Path) -> None:
    """Generate a clean pipeline flowchart diagram for reporting and slides."""
    fig, ax = plt.subplots(figsize=(11.5, 8.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.25, 12.1)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, facecolor="#EAF2F8", edgecolor="#2C5F8A"):
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color="#102A43",
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            body,
            ha="center",
            va="center",
            fontsize=9.0,
            color="#243B53",
        )

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#334E68", mutation_scale=14),
        )

    ax.text(
        5.0,
        11.55,
        "Flowchart Pipeline Model — Sleep Disorder Classifier",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#102A43",
    )

    draw_box(
        2.0,
        9.9,
        6.0,
        1.1,
        "1. Input Dataset Publik (CSV)",
        "Sleep Health & Lifestyle (374 sampel, 13 kolom)\nTarget: None (0) | Insomnia (1) | Sleep Apnea (2)",
        facecolor="#E8F5E9",
        edgecolor="#2E7D32",
    )
    draw_arrow(5.0, 9.85, 5.0, 9.2)

    draw_box(
        1.4,
        7.85,
        7.2,
        1.25,
        "2. Data Cleaning & Feature Engineering",
        "Hapus Person ID • Normalisasi 'Normal Weight' -> 'Normal'\nPecah Blood Pressure -> Systolic_BP & Diastolic_BP",
        facecolor="#EAF2F8",
        edgecolor="#2C5F8A",
    )
    draw_arrow(5.0, 7.8, 5.0, 7.2)

    draw_box(
        1.4,
        5.85,
        7.2,
        1.25,
        "3. Stratified Split & Leakage-Free Preprocessing",
        "Stratified Train-Test Split (80% Train / 20% Test)\nColumnTransformer: StandardScaler (Numerik) + OneHotEncoder (Kategori)",
        facecolor="#EAF2F8",
        edgecolor="#2C5F8A",
    )
    draw_arrow(5.0, 5.8, 5.0, 5.2)

    draw_box(
        0.5,
        3.6,
        9.0,
        1.5,
        "4. Pelatihan, Tuning & Komparasi Multi-Model (Stratified CV)",
        "ML: Logistic Regression | Random Forest | Gradient Boosting | SVM (RBF)\nPembanding Neural Network: MLPClassifier • Hyperparameter Tuning (GridSearchCV)",
        facecolor="#FFF8E1",
        edgecolor="#B7791F",
    )
    draw_arrow(5.0, 3.55, 5.0, 2.95)

    draw_box(
        0.9,
        1.6,
        8.2,
        1.25,
        "5. Evaluasi, Audit Duplikat & Studi Ablasi Fitur",
        "Accuracy, Macro F1/Recall, ROC-AUC, Repeated CV (5x5), Confusion Matrix\nFeature Importance, Sensitivitas 374 vs 132 Profil Unik, & Ablasi Fitur",
        facecolor="#F3E8FF",
        edgecolor="#6B46C1",
    )
    draw_arrow(5.0, 1.55, 5.0, 0.95)

    draw_box(
        1.9,
        0.08,
        6.2,
        0.78,
        "6. Simpan Model Terbaik & Antarmuka Inferensi",
        "best_model.joblib + predict_patient() -> Siap Demo & Integrasi Web App",
        facecolor="#E6FFFA",
        edgecolor="#2C7A7B",
    )

    plt.tight_layout()
    fig.savefig(output_dir / "pipeline_flowchart.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(summary_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot side-by-side comparison of evaluation metrics across models."""
    plot_cols = ["Test Accuracy", "Macro Recall", "Macro F1", "ROC-AUC (OvR)"]
    melted = summary_df.melt(
        id_vars="Model",
        value_vars=plot_cols,
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    sns.barplot(
        data=melted,
        x="Model",
        y="Score",
        hue="Metric",
        palette="viridis",
        ax=ax,
    )
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.3f}",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax.set_ylim(0, 1.15)
    ax.set_title("Perbandingan Performa Model pada Data Uji (20%)", fontweight="bold", pad=28)
    ax.set_ylabel("Skor (0.0 - 1.0)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelsize=9.5)
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=4,
        frameon=True,
    )
    plt.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    cms: Dict[str, np.ndarray],
    labels: List[str],
    output_dir: Path,
) -> None:
    """Plot a clean grid of confusion matrices for all trained models."""
    n_models = len(cms)
    ncols = 3 if n_models > 4 else 2
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.3 * nrows))
    axes_flat = np.atleast_1d(axes).flatten()

    for idx, (model_name, cm) in enumerate(cms.items()):
        ax = axes_flat[idx]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(model_name, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")

    for extra_idx in range(n_models, len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    fig.suptitle("Confusion Matrix per Model (Test Set)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(rf_pipeline, output_dir: Path) -> pd.DataFrame:
    """Extract and plot top feature importances from the Random Forest pipeline."""
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    clf = rf_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    fi_df = pd.DataFrame(
        {"Feature": clean_names, "Importance": clf.feature_importances_}
    ).sort_values("Importance", ascending=False)

    top_df = fi_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.barh(top_df["Feature"], top_df["Importance"], color="#2C7FB8")
    for idx, val in enumerate(top_df["Importance"]):
        ax.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.8)

    ax.set_xlim(0, top_df["Importance"].max() * 1.16)
    ax.set_title("Top 12 Feature Importance (Random Forest)", fontweight="bold")
    ax.set_xlabel("Mean Decrease in Impurity")
    plt.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return fi_df


def run_dedup_sensitivity(clean_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Compare 5-fold CV performance on full 374 rows vs 132 deduplicated profiles."""
    dedup_df = clean_df.drop_duplicates().reset_index(drop=True)
    datasets = [
        ("Full Dataset (374)", clean_df),
        ("Deduplicated Profiles (132)", dedup_df),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows: List[Dict[str, Any]] = []

    for label, frame in datasets:
        X_sub, y_sub = split_features_target(frame, encode_target=True)
        pipes = build_model_pipelines(random_state=42)
        for name, pipe in pipes.items():
            res = cross_validate(
                pipe,
                X_sub,
                y_sub,
                cv=cv,
                scoring=["accuracy", "f1_macro"],
                n_jobs=-1,
            )
            rows.append(
                {
                    "Dataset Variant": label,
                    "Samples": int(len(frame)),
                    "Model": name,
                    "CV Accuracy Mean": round(float(res["test_accuracy"].mean()), 4),
                    "CV Accuracy Std": round(float(res["test_accuracy"].std()), 4),
                    "CV F1-Macro Mean": round(float(res["test_f1_macro"].mean()), 4),
                }
            )

    dedup_res = pd.DataFrame(rows)
    dedup_res.to_csv(output_dir / "dedup_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    sns.barplot(
        data=dedup_res,
        x="Model",
        y="CV Accuracy Mean",
        hue="Dataset Variant",
        palette=["#2C7FB8", "#E67E22"],
        ax=ax,
    )
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.3f}",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_ylim(0, 1.12)
    ax.set_title(
        "Uji Sensitivitas Profil Duplikat (5-Fold CV Accuracy: 374 Penuh vs 132 Unik)",
        fontweight="bold",
        pad=26,
    )
    ax.set_ylabel("5-Fold CV Accuracy")
    ax.set_xlabel("")
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=2,
        frameon=True,
    )
    plt.tight_layout()
    fig.savefig(output_dir / "dedup_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return dedup_res


def run_ablation_study(
    clean_df: pd.DataFrame,
    reference_model_name: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Measure feature-group ablation impact via 5-Fold Stratified CV."""
    X_full, y_full = split_features_target(clean_df, encode_target=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    ablation_configs = [
        ("Semua Fitur (12)", []),
        ("Tanpa Blood Pressure", ["Systolic_BP", "Diastolic_BP"]),
        ("Tanpa BMI Category", ["BMI Category"]),
        ("Tanpa Stress & Sleep", ["Stress Level", "Sleep Duration", "Quality of Sleep"]),
        ("Tanpa Occupation", ["Occupation"]),
        ("Tanpa Aktivitas & Langkah", ["Physical Activity Level", "Daily Steps"]),
    ]

    rows: List[Dict[str, Any]] = []
    baseline_acc = None

    for config_name, drop_cols in ablation_configs:
        num_cols = [c for c in NUMERIC_FEATURES if c not in drop_cols]
        cat_cols = [c for c in CATEGORICAL_FEATURES if c not in drop_cols]
        pipe = build_model_pipelines(
            random_state=42,
            numeric_features=num_cols,
            categorical_features=cat_cols,
        )[reference_model_name]

        res = cross_validate(
            pipe,
            X_full[num_cols + cat_cols],
            y_full,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=-1,
        )
        acc_mean = float(res["test_accuracy"].mean())
        f1_mean = float(res["test_f1_macro"].mean())
        if baseline_acc is None:
            baseline_acc = acc_mean

        rows.append(
            {
                "Configuration": config_name,
                "Reference Model": reference_model_name,
                "Features Used": len(num_cols) + len(cat_cols),
                "CV Accuracy Mean": round(acc_mean, 4),
                "CV F1-Macro Mean": round(f1_mean, 4),
                "Delta Accuracy": round(acc_mean - baseline_acc, 4),
            }
        )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(output_dir / "ablation_study.csv", index=False)

    plot_df = ablation_df.iloc[::-1]
    colors = ["#2E7D32" if c == "Semua Fitur (12)" else "#4C78A8" for c in plot_df["Configuration"]]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(plot_df["Configuration"], plot_df["CV Accuracy Mean"], color=colors)
    for idx, (_, r) in enumerate(plot_df.iterrows()):
        delta_txt = "" if r["Configuration"] == "Semua Fitur (12)" else f" ({r['Delta Accuracy']:+.3f})"
        ax.text(
            r["CV Accuracy Mean"] + 0.006,
            idx,
            f"{r['CV Accuracy Mean']:.3f}{delta_txt}",
            va="center",
            fontsize=8.8,
        )
    ax.set_xlim(0, 1.08)
    ax.set_title(
        f"Studi Ablasi Fitur (5-Fold CV Accuracy — Model: {reference_model_name})",
        fontweight="bold",
    )
    ax.set_xlabel("5-Fold CV Accuracy")
    plt.tight_layout()
    fig.savefig(output_dir / "ablation_study.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return ablation_df


def run_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tune: bool = False,
) -> pd.DataFrame:
    """Execute full preprocessing, training, repeated CV, evaluation, ablation, and saving."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(data_path)
    clean_df = clean_dataset(raw_df)
    X, y = split_features_target(clean_df, encode_target=True)

    generate_eda_plots(clean_df, output_dir)
    generate_flowchart(output_dir)

    X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size=0.2, random_state=42)

    pipelines = build_model_pipelines(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rep_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    label_names = [c for c in CLASS_ORDER if LABEL_TO_ID[c] in set(y.unique())]
    label_ids = [LABEL_TO_ID[c] for c in label_names]

    rows: List[Dict[str, Any]] = []
    confusion_matrices: Dict[str, np.ndarray] = {}
    detailed_reports: Dict[str, Any] = {}
    best_model_name = None
    best_model_pipe = None
    best_score = -1.0
    rf_pipe_for_fi = None

    for name, pipe in pipelines.items():
        if tune and name in PARAM_GRIDS:
            search = GridSearchCV(
                estimator=pipe,
                param_grid=PARAM_GRIDS[name],
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            fitted_pipe = search.best_estimator_
            best_params = search.best_params_
        else:
            fitted_pipe = pipe.fit(X_train, y_train)
            best_params = {}

        cv_res = cross_validate(
            fitted_pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=-1,
        )
        rep_res = cross_validate(
            fitted_pipe,
            X_train,
            y_train,
            cv=rep_cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=-1,
        )

        y_pred = fitted_pipe.predict(X_test)
        y_proba = fitted_pipe.predict_proba(X_test)
        pipe_classes = list(fitted_pipe.classes_)
        col_indices = [pipe_classes.index(c) for c in label_ids]
        y_proba_aligned = y_proba[:, col_indices]

        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        roc_auc = roc_auc_score(
            pd.get_dummies(y_test)[label_ids].values,
            y_proba_aligned,
            average="macro",
            multi_class="ovr",
        )

        cm = confusion_matrix(y_test, y_pred, labels=label_ids)
        confusion_matrices[name] = cm
        detailed_reports[name] = {
            "best_params": best_params,
            "classification_report": classification_report(
                y_test,
                y_pred,
                labels=label_ids,
                target_names=label_names,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": cm.tolist(),
        }

        rows.append(
            {
                "Model": name,
                "CV Accuracy Mean": round(float(cv_res["test_accuracy"].mean()), 4),
                "CV Accuracy Std": round(float(cv_res["test_accuracy"].std()), 4),
                "Rep-CV Accuracy Mean": round(float(rep_res["test_accuracy"].mean()), 4),
                "Rep-CV Accuracy Std": round(float(rep_res["test_accuracy"].std()), 4),
                "Test Accuracy": round(float(acc), 4),
                "Macro Precision": round(float(prec_macro), 4),
                "Macro Recall": round(float(rec_macro), 4),
                "Macro F1": round(float(f1_macro), 4),
                "Weighted F1": round(float(f1_weighted), 4),
                "ROC-AUC (OvR)": round(float(roc_auc), 4),
            }
        )

        if name == "Random Forest":
            rf_pipe_for_fi = fitted_pipe

        if f1_macro > best_score or (np.isclose(f1_macro, best_score) and acc > rows[-1]["Test Accuracy"]):
            best_score = f1_macro
            best_model_name = name
            best_model_pipe = fitted_pipe

    summary_df = pd.DataFrame(rows).sort_values(
        by=["Macro F1", "Test Accuracy", "ROC-AUC (OvR)"],
        ascending=False,
    ).reset_index(drop=True)

    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    plot_model_comparison(summary_df, output_dir)
    plot_confusion_matrices(confusion_matrices, label_names, output_dir)

    top_features = []
    if rf_pipe_for_fi is not None:
        fi_df = plot_feature_importance(rf_pipe_for_fi, output_dir)
        top_features = fi_df.head(10).to_dict(orient="records")

    if best_model_pipe is not None:
        joblib.dump(best_model_pipe, output_dir / "best_model.joblib")

    dedup_df = run_dedup_sensitivity(clean_df, output_dir)
    ablation_df = run_ablation_study(
        clean_df,
        reference_model_name=best_model_name or "Random Forest",
        output_dir=output_dir,
    )

    metadata = {
        "dataset_rows": int(len(clean_df)),
        "unique_feature_profiles": int(clean_df.drop_duplicates().shape[0]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": clean_df["Sleep Disorder"].value_counts().to_dict(),
        "tuning_enabled": tune,
        "best_model": best_model_name,
        "summary": summary_df.to_dict(orient="records"),
        "top_features_rf": top_features,
        "dedup_sensitivity": dedup_df.to_dict(orient="records"),
        "ablation_study": ablation_df.to_dict(orient="records"),
        "detailed_reports": detailed_reports,
    }
    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Sleep Disorder Classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV dataset.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run GridSearchCV hyperparameter tuning + Repeated Stratified CV.",
    )
    args = parser.parse_args()

    summary_df = run_pipeline(data_path=args.data, output_dir=args.out, tune=args.tune)
    print("\n=== Evaluation Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
