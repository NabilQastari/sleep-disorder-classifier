"""Clinical Screening Web Application for Sleep Disorder Classifier."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.predict import DEMO_PATIENTS, get_web_form_schema, predict_patient

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Sleep Disorder Classifier | Clinical Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
        color: #F8FAFC;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(45, 212, 191, 0.16);
        color: #5EEAD4;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.5;
    }
    .section-card {
        background: rgba(148, 163, 184, 0.07);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .section-heading {
        font-size: 0.95rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin: 0 0 0.75rem 0;
        color: #0F766E;
        text-transform: uppercase;
    }
    .result-card {
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .result-none {
        background: rgba(16, 185, 129, 0.10);
        border-color: #10B981;
    }
    .result-insomnia {
        background: rgba(245, 158, 11, 0.12);
        border-color: #F59E0B;
    }
    .result-apnea {
        background: rgba(239, 68, 68, 0.11);
        border-color: #EF4444;
    }
    .result-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.82;
        margin-bottom: 0.25rem;
    }
    .result-class {
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        line-height: 1.15;
    }
    .result-meta {
        font-size: 0.92rem;
        opacity: 0.9;
        margin: 0;
    }
    .prob-row {
        margin-bottom: 0.8rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.9rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .prob-track {
        width: 100%;
        height: 11px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }
    .disclaimer-box {
        background: rgba(14, 165, 233, 0.08);
        border: 1px solid rgba(14, 165, 233, 0.28);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        font-size: 0.86rem;
        line-height: 1.5;
        margin-top: 0.8rem;
    }
    .insight-note {
        background: rgba(15, 118, 110, 0.08);
        border-left: 4px solid #0F766E;
        padding: 0.85rem 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
        line-height: 1.55;
        margin-bottom: 0.9rem;
    }
    .factor-chip {
        display: inline-block;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
    .chip-risk {
        background: rgba(239, 68, 68, 0.13);
        color: #DC2626;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .chip-watch {
        background: rgba(245, 158, 11, 0.15);
        color: #B45309;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .chip-good {
        background: rgba(16, 185, 129, 0.13);
        color: #047857;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FIELD_KEYS = {
    "Gender": "input_gender",
    "Age": "input_age",
    "Occupation": "input_occupation",
    "Sleep Duration": "input_sleep_duration",
    "Quality of Sleep": "input_quality_of_sleep",
    "Physical Activity Level": "input_physical_activity",
    "Stress Level": "input_stress_level",
    "BMI Category": "input_bmi_category",
    "Systolic_BP": "input_systolic_bp",
    "Diastolic_BP": "input_diastolic_bp",
    "Heart Rate": "input_heart_rate",
    "Daily Steps": "input_daily_steps",
}

PRESET_SHORT_LABELS = [
    "Healthy Young Adult",
    "Sleep Apnea Risk",
    "High-Stress Insomnia",
    "Short-Sleep Insomnia",
    "Optimal Active Profile",
]


@st.cache_data
def load_schema() -> Dict[str, Any]:
    return get_web_form_schema()


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _width_kwargs(fn: Any) -> Dict[str, Any]:
    """Return stretch-width kwargs compatible across Streamlit versions."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def render_image(path: Path, caption: str) -> None:
    """Render an image cleanly across Streamlit versions."""
    if not path.exists():
        st.warning(f"Visualisasi tidak ditemukan: `{path.name}`")
        return
    params = inspect.signature(st.image).parameters
    if "width" in params:
        st.image(str(path), caption=caption, width="stretch")
    elif "use_container_width" in params:
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.image(str(path), caption=caption, use_column_width=True)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _parse_preset_to_values(
    preset: Dict[str, Any], schema: Dict[str, Any]
) -> Dict[str, Any]:
    bounds = schema["numeric_bounds"]
    s_bp, d_bp = str(preset["Blood Pressure"]).split("/")
    bmi = preset["BMI Category"]
    if bmi == "Normal Weight":
        bmi = "Normal"

    return {
        "Gender": preset["Gender"],
        "Age": int(_clamp(preset["Age"], bounds["Age"]["min"], bounds["Age"]["max"])),
        "Occupation": preset["Occupation"],
        "Sleep Duration": round(
            float(
                _clamp(
                    preset["Sleep Duration"],
                    bounds["Sleep Duration"]["min"],
                    bounds["Sleep Duration"]["max"],
                )
            ),
            1,
        ),
        "Quality of Sleep": int(
            _clamp(
                preset["Quality of Sleep"],
                bounds["Quality of Sleep"]["min"],
                bounds["Quality of Sleep"]["max"],
            )
        ),
        "Physical Activity Level": int(
            _clamp(
                preset["Physical Activity Level"],
                bounds["Physical Activity Level"]["min"],
                bounds["Physical Activity Level"]["max"],
            )
        ),
        "Stress Level": int(
            _clamp(
                preset["Stress Level"],
                bounds["Stress Level"]["min"],
                bounds["Stress Level"]["max"],
            )
        ),
        "BMI Category": bmi,
        "Systolic_BP": int(
            _clamp(
                float(s_bp),
                bounds["Systolic_BP"]["min"],
                bounds["Systolic_BP"]["max"],
            )
        ),
        "Diastolic_BP": int(
            _clamp(
                float(d_bp),
                bounds["Diastolic_BP"]["min"],
                bounds["Diastolic_BP"]["max"],
            )
        ),
        "Heart Rate": int(
            _clamp(
                preset["Heart Rate"],
                bounds["Heart Rate"]["min"],
                bounds["Heart Rate"]["max"],
            )
        ),
        "Daily Steps": int(
            _clamp(
                preset["Daily Steps"],
                bounds["Daily Steps"]["min"],
                bounds["Daily Steps"]["max"],
            )
        ),
    }


def init_session_state(schema: Dict[str, Any]) -> None:
    if "initialized" in st.session_state:
        return

    default_preset = DEMO_PATIENTS[0]
    initial_values = _parse_preset_to_values(default_preset, schema)
    for field, key in FIELD_KEYS.items():
        st.session_state[key] = initial_values[field]
    st.session_state["active_preset_name"] = default_preset["case_name"]
    st.session_state["initialized"] = True


def apply_preset(preset_index: int) -> None:
    schema = load_schema()
    preset = DEMO_PATIENTS[preset_index]
    values = _parse_preset_to_values(preset, schema)
    for field, key in FIELD_KEYS.items():
        st.session_state[key] = values[field]
    st.session_state["active_preset_name"] = preset["case_name"]


def reset_to_median() -> None:
    schema = load_schema()
    bounds = schema["numeric_bounds"]
    cat_opts = schema["categorical_options"]
    st.session_state[FIELD_KEYS["Gender"]] = cat_opts["Gender"][0]
    st.session_state[FIELD_KEYS["Occupation"]] = cat_opts["Occupation"][0]
    st.session_state[FIELD_KEYS["BMI Category"]] = (
        "Normal" if "Normal" in cat_opts["BMI Category"] else cat_opts["BMI Category"][0]
    )
    st.session_state[FIELD_KEYS["Age"]] = int(round(bounds["Age"]["default"]))
    st.session_state[FIELD_KEYS["Sleep Duration"]] = round(
        float(bounds["Sleep Duration"]["default"]), 1
    )
    st.session_state[FIELD_KEYS["Quality of Sleep"]] = int(
        round(bounds["Quality of Sleep"]["default"])
    )
    st.session_state[FIELD_KEYS["Physical Activity Level"]] = int(
        round(bounds["Physical Activity Level"]["default"])
    )
    st.session_state[FIELD_KEYS["Stress Level"]] = int(
        round(bounds["Stress Level"]["default"])
    )
    st.session_state[FIELD_KEYS["Systolic_BP"]] = int(
        round(bounds["Systolic_BP"]["default"])
    )
    st.session_state[FIELD_KEYS["Diastolic_BP"]] = int(
        round(bounds["Diastolic_BP"]["default"])
    )
    st.session_state[FIELD_KEYS["Heart Rate"]] = int(
        round(bounds["Heart Rate"]["default"])
    )
    st.session_state[FIELD_KEYS["Daily Steps"]] = int(
        round(bounds["Daily Steps"]["default"])
    )
    st.session_state["active_preset_name"] = "Custom / Median Baseline"


def collect_patient_profile() -> Dict[str, Any]:
    return {field: st.session_state[key] for field, key in FIELD_KEYS.items()}


def analyze_risk_factors(profile: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    """Return categorized (high_risk, watch_list, protective) clinical indicators."""
    high_risk: List[str] = []
    watch_list: List[str] = []
    protective: List[str] = []

    s_bp = profile["Systolic_BP"]
    d_bp = profile["Diastolic_BP"]
    if s_bp >= 140 or d_bp >= 90:
        high_risk.append(f"Tekanan darah tinggi ({s_bp}/{d_bp} mmHg)")
    elif s_bp >= 130 or d_bp >= 85:
        watch_list.append(f"Tekanan darah meningkat ({s_bp}/{d_bp} mmHg)")
    else:
        protective.append(f"Tekanan darah normal ({s_bp}/{d_bp} mmHg)")

    bmi = profile["BMI Category"]
    if bmi == "Obese":
        high_risk.append("Kategori BMI Obese (faktor risiko kuat Sleep Apnea)")
    elif bmi == "Overweight":
        watch_list.append("Kategori BMI Overweight")
    else:
        protective.append("Kategori BMI Normal")

    sleep_dur = profile["Sleep Duration"]
    if sleep_dur < 6.5:
        high_risk.append(f"Durasi tidur singkat ({sleep_dur:.1f} jam/malam)")
    elif sleep_dur < 7.0:
        watch_list.append(f"Durasi tidur sedikit di bawah ideal ({sleep_dur:.1f} jam)")
    else:
        protective.append(f"Durasi tidur memadai ({sleep_dur:.1f} jam)")

    quality = profile["Quality of Sleep"]
    if quality <= 5:
        high_risk.append(f"Kualitas tidur rendah ({quality}/10)")
    elif quality == 6:
        watch_list.append(f"Kualitas tidur moderat ({quality}/10)")
    else:
        protective.append(f"Kualitas tidur baik ({quality}/10)")

    stress = profile["Stress Level"]
    if stress >= 7:
        high_risk.append(f"Tingkat stres tinggi ({stress}/10)")
    elif stress >= 5:
        watch_list.append(f"Tingkat stres sedang ({stress}/10)")
    else:
        protective.append(f"Tingkat stres terkendali ({stress}/10)")

    hr = profile["Heart Rate"]
    if hr >= 80:
        watch_list.append(f"Detak jantung istirahat cenderung tinggi ({hr} bpm)")
    elif hr <= 72:
        protective.append(f"Detak jantung istirahat stabil ({hr} bpm)")

    steps = profile["Daily Steps"]
    activity = profile["Physical Activity Level"]
    if steps < 5000 or activity < 40:
        watch_list.append(f"Aktivitas harian rendah ({steps:,} langkah, {activity} mnt)")
    elif steps >= 7500 and activity >= 60:
        protective.append(f"Aktivitas fisik aktif ({steps:,} langkah, {activity} mnt)")

    return high_risk, watch_list, protective


def render_screening_tab(schema: Dict[str, Any]) -> None:
    bounds = schema["numeric_bounds"]
    cat_opts = schema["categorical_options"]

    st.markdown("### Quick Patient Presets")
    st.caption(
        "Pilih salah satu skenario pasien di bawah untuk mengisi seluruh parameter secara otomatis dan melihat hasil skrining instan."
    )

    preset_cols = st.columns(len(DEMO_PATIENTS))
    for idx, (col, patient) in enumerate(zip(preset_cols, DEMO_PATIENTS)):
        short_label = (
            PRESET_SHORT_LABELS[idx]
            if idx < len(PRESET_SHORT_LABELS)
            else f"Preset {idx + 1}"
        )
        with col:
            st.button(
                short_label,
                key=f"preset_btn_{idx}",
                help=patient["case_name"],
                on_click=apply_preset,
                args=(idx,),
                **_width_kwargs(st.button),
            )

    active_name = st.session_state.get("active_preset_name", "Custom Input")
    st.caption(f"Skenario aktif: **{active_name}**")
    st.divider()

    form_col, result_col = st.columns([1.15, 0.95], gap="large")

    with form_col:
        st.markdown("#### Patient Screening Form")

        # 1. Demografi
        st.markdown('<div class="section-heading">1. Demografi</div>', unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        with d1:
            st.selectbox(
                "Gender",
                options=cat_opts["Gender"],
                key=FIELD_KEYS["Gender"],
            )
        with d2:
            st.slider(
                "Age (tahun)",
                min_value=int(bounds["Age"]["min"]),
                max_value=int(bounds["Age"]["max"]),
                step=1,
                key=FIELD_KEYS["Age"],
            )
        with d3:
            st.selectbox(
                "Occupation",
                options=cat_opts["Occupation"],
                key=FIELD_KEYS["Occupation"],
            )

        # 2. Kebiasaan Tidur & Gaya Hidup
        st.markdown(
            '<div class="section-heading" style="margin-top:0.8rem;">2. Kebiasaan Tidur & Gaya Hidup</div>',
            unsafe_allow_html=True,
        )
        l1, l2 = st.columns(2)
        with l1:
            sleep_val = st.slider(
                "Sleep Duration (jam/malam)",
                min_value=float(bounds["Sleep Duration"]["min"]),
                max_value=float(bounds["Sleep Duration"]["max"]),
                step=0.1,
                format="%.1f jam",
                key=FIELD_KEYS["Sleep Duration"],
            )
            sleep_hours = int(sleep_val)
            sleep_minutes = int(round((sleep_val - sleep_hours) * 60))
            if sleep_minutes == 60:
                sleep_hours += 1
                sleep_minutes = 0
            st.caption(f"≈ {sleep_hours} jam {sleep_minutes} menit")
            st.slider(
                "Physical Activity Level (menit/hari)",
                min_value=int(bounds["Physical Activity Level"]["min"]),
                max_value=int(bounds["Physical Activity Level"]["max"]),
                step=5,
                key=FIELD_KEYS["Physical Activity Level"],
            )
        with l2:
            st.slider(
                "Quality of Sleep (skala 1–10)",
                min_value=int(bounds["Quality of Sleep"]["min"]),
                max_value=int(bounds["Quality of Sleep"]["max"]),
                step=1,
                key=FIELD_KEYS["Quality of Sleep"],
            )
            st.slider(
                "Stress Level (skala 1–10)",
                min_value=int(bounds["Stress Level"]["min"]),
                max_value=int(bounds["Stress Level"]["max"]),
                step=1,
                key=FIELD_KEYS["Stress Level"],
            )

        st.slider(
            "Daily Steps (langkah/hari)",
            min_value=int(bounds["Daily Steps"]["min"]),
            max_value=int(bounds["Daily Steps"]["max"]),
            step=100,
            key=FIELD_KEYS["Daily Steps"],
        )

        # 3. Pengukuran Fisiologis
        st.markdown(
            '<div class="section-heading" style="margin-top:0.8rem;">3. Pengukuran Fisiologis</div>',
            unsafe_allow_html=True,
        )
        p1, p2 = st.columns(2)
        with p1:
            st.selectbox(
                "BMI Category",
                options=cat_opts["BMI Category"],
                key=FIELD_KEYS["BMI Category"],
            )
            st.slider(
                "Systolic BP (mmHg)",
                min_value=int(bounds["Systolic_BP"]["min"]),
                max_value=int(bounds["Systolic_BP"]["max"]),
                step=1,
                key=FIELD_KEYS["Systolic_BP"],
            )
        with p2:
            st.slider(
                "Heart Rate (bpm)",
                min_value=int(bounds["Heart Rate"]["min"]),
                max_value=int(bounds["Heart Rate"]["max"]),
                step=1,
                key=FIELD_KEYS["Heart Rate"],
            )
            st.slider(
                "Diastolic BP (mmHg)",
                min_value=int(bounds["Diastolic_BP"]["min"]),
                max_value=int(bounds["Diastolic_BP"]["max"]),
                step=1,
                key=FIELD_KEYS["Diastolic_BP"],
            )

        b1, b2 = st.columns([2, 1])
        with b1:
            st.button(
                "Run Screening Assessment",
                type="primary",
                **_width_kwargs(st.button),
            )
        with b2:
            st.button(
                "Reset Median",
                on_click=reset_to_median,
                **_width_kwargs(st.button),
            )

    with result_col:
        st.markdown("#### Screening Result & Risk Interpretation")
        profile = collect_patient_profile()

        try:
            prediction = predict_patient(profile)
        except Exception as exc:
            st.error(f"Gagal menjalankan inferensi model: {exc}")
            return

        pred_class = prediction["predicted_class"]
        probs = prediction["probabilities_pct"]
        confidence = probs.get(pred_class, 0.0)

        card_meta = {
            "None": (
                "result-none",
                "No Sleep Disorder Detected",
                "Profil saat ini menunjukkan indikasi pola tidur dan parameter fisiologis yang relatif stabil.",
            ),
            "Insomnia": (
                "result-insomnia",
                "Elevated Risk: Insomnia",
                "Profil menunjukkan pola yang konsisten dengan risiko gangguan memulai atau mempertahankan tidur.",
            ),
            "Sleep Apnea": (
                "result-apnea",
                "Elevated Risk: Sleep Apnea",
                "Profil menunjukkan indikasi risiko gangguan pernapasan saat tidur; disarankan evaluasi klinis lanjutan.",
            ),
        }
        css_cls, headline, summary_text = card_meta.get(
            pred_class,
            ("result-none", pred_class, "Hasil klasifikasi skrining awal."),
        )

        st.markdown(
            f"""
            <div class="result-card {css_cls}">
                <div class="result-label">Predicted Screening Class</div>
                <div class="result-class">{headline}</div>
                <p class="result-meta"><strong>Confidence:</strong> {confidence:.2f}% &nbsp;|&nbsp;
                <strong>Blood Pressure:</strong> {profile['Systolic_BP']}/{profile['Diastolic_BP']} mmHg &nbsp;|&nbsp;
                <strong>BMI:</strong> {profile['BMI Category']}</p>
                <p class="result-meta" style="margin-top:0.4rem;">{summary_text}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probabilitas 3 kelas
        st.markdown("**Class Probability Distribution**")
        bar_colors = {
            "None": "#10B981",
            "Insomnia": "#F59E0B",
            "Sleep Apnea": "#EF4444",
        }
        for cls_name in schema["target_classes"]:
            pct = float(probs.get(cls_name, 0.0))
            color = bar_colors.get(cls_name, "#0EA5E9")
            st.markdown(
                f"""
                <div class="prob-row">
                    <div class="prob-header">
                        <span>{cls_name}</span>
                        <span>{pct:.2f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill" style="width:{min(max(pct, 0.0), 100.0):.2f}%; background:{color};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Interpretasi faktor risiko
        high_risk, watch_list, protective = analyze_risk_factors(profile)
        st.markdown("**Key Clinical Indicators Observed**")
        chips_html = ""
        for item in high_risk:
            chips_html += f'<span class="factor-chip chip-risk">● {item}</span>'
        for item in watch_list:
            chips_html += f'<span class="factor-chip chip-watch">▲ {item}</span>'
        for item in protective:
            chips_html += f'<span class="factor-chip chip-good">✓ {item}</span>'
        st.markdown(chips_html, unsafe_allow_html=True)

        # Disclaimer medis
        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Medical Disclaimer:</strong> Sistem ini merupakan alat <em>skrining awal berbasis data</em>
                (data-driven screening) untuk membantu mengidentifikasi potensi risiko gangguan tidur secara cepat.
                Hasil prediksi <strong>bukan merupakan diagnosis medis</strong> dan tidak menggantikan konsultasi dokter
                atau pemeriksaan klinis standar seperti Polisomnografi (PSG).
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_insights_tab() -> None:
    metrics_df = load_csv(OUTPUTS_DIR / "metrics_summary.csv")
    dedup_df = load_csv(OUTPUTS_DIR / "dedup_sensitivity.csv")
    ablation_df = load_csv(OUTPUTS_DIR / "ablation_study.csv")

    st.markdown("### Comparative Model Benchmark (Tuned Pipeline)")
    if metrics_df is not None and not metrics_df.empty:
        best_acc_row = metrics_df.loc[metrics_df["Test Accuracy"].idxmax()]
        best_f1_row = metrics_df.loc[metrics_df["Macro F1"].idxmax()]
        best_auc_row = metrics_df.loc[metrics_df["ROC-AUC (OvR)"].idxmax()]
        best_rep_row = metrics_df.loc[metrics_df["Rep-CV Accuracy Mean"].idxmax()]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Best Test Accuracy",
            f"{best_acc_row['Test Accuracy'] * 100:.2f}%",
            best_acc_row["Model"],
        )
        k2.metric(
            "Best Macro F1",
            f"{best_f1_row['Macro F1']:.4f}",
            best_f1_row["Model"],
        )
        k3.metric(
            "Best ROC-AUC (OvR)",
            f"{best_auc_row['ROC-AUC (OvR)']:.4f}",
            best_auc_row["Model"],
        )
        k4.metric(
            "Best Repeated CV (5×5)",
            f"{best_rep_row['Rep-CV Accuracy Mean'] * 100:.2f}%",
            best_rep_row["Model"],
        )

        st.dataframe(
            metrics_df.style.format(
                {
                    "CV Accuracy Mean": "{:.4f}",
                    "CV Accuracy Std": "{:.4f}",
                    "Rep-CV Accuracy Mean": "{:.4f}",
                    "Rep-CV Accuracy Std": "{:.4f}",
                    "Test Accuracy": "{:.4f}",
                    "Macro Precision": "{:.4f}",
                    "Macro Recall": "{:.4f}",
                    "Macro F1": "{:.4f}",
                    "Weighted F1": "{:.4f}",
                    "ROC-AUC (OvR)": "{:.4f}",
                }
            ).highlight_max(
                subset=[
                    "CV Accuracy Mean",
                    "Rep-CV Accuracy Mean",
                    "Test Accuracy",
                    "Macro F1",
                    "ROC-AUC (OvR)",
                ],
                color="rgba(16, 185, 129, 0.22)",
            ),
            hide_index=True,
            **_width_kwargs(st.dataframe),
        )
    else:
        st.warning("File `outputs/metrics_summary.csv` tidak ditemukan.")

    st.divider()

    # 1. Pipeline Flowchart
    st.markdown("### 1. End-to-End Modeling & Screening Pipeline")
    st.markdown(
        """
        <div class="insight-note">
            Alur sistem dirancang bebas kebocoran data (<em>leakage-free</em>): pembersihan label <code>None</code>,
            normalisasi <code>BMI Category</code>, pemecahan <code>Blood Pressure</code> menjadi sistolik & diastolik,
            stratified split 80:20, transformasi fitur dalam <code>ColumnTransformer</code>, hingga pembandingan 5 model
            (4 model klasik + 1 pembanding neural network MLP) dengan hyperparameter tuning <code>GridSearchCV</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_image(
        OUTPUTS_DIR / "pipeline_flowchart.png",
        "Arsitektur pipeline preprocessing, training, validasi, dan inferensi web.",
    )

    st.divider()

    # 2. Model Comparison & Confusion Matrices
    st.markdown("### 2. Model Performance & Error Profile")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="insight-note">
                <strong>Random Forest</strong> meraih Test Accuracy tertinggi (<code>93.33%</code>) dan Macro F1 tertinggi
                (<code>0.9009</code>), sehingga dipilih sebagai model inferensi aktif. <strong>SVM (RBF)</strong> meraih
                ROC-AUC tertinggi (<code>0.9560</code>), sedangkan <strong>Logistic Regression</strong> paling stabil pada
                Repeated Stratified CV 5×5 (<code>91.37%</code>).
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_image(
            OUTPUTS_DIR / "model_comparison.png",
            "Perbandingan akurasi CV, Test Accuracy, Macro F1, dan ROC-AUC pada 5 model.",
        )
    with c2:
        st.markdown(
            """
            <div class="insight-note">
                Matriks konfusi memperlihatkan kemampuan skrining yang sangat bersih terhadap kelas sehat (<code>None</code>),
                dengan mayoritas kesalahan minor terjadi pada batas tumpang tindih antara <code>Insomnia</code> dan
                <code>Sleep Apnea</code> yang sama-sama memiliki durasi tidur pendek dan tekanan darah tinggi.
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_image(
            OUTPUTS_DIR / "confusion_matrices.png",
            "Confusion Matrix pada test set (20% stratified split) untuk seluruh model.",
        )

    st.divider()

    # 3. Feature Importance
    st.markdown("### 3. Feature Importance & Clinical Interpretability")
    st.markdown(
        """
        <div class="insight-note">
            Indikator fisiologis seperti <strong>Blood Pressure (Systolic & Diastolic)</strong> dan
            <strong>BMI Category</strong>, bersama <strong>Sleep Duration</strong> serta faktor pekerjaan
            (<code>Occupation</code>), menjadi kontributor utama keputusan model — sejalan dengan literatur klinis
            gangguan tidur modern.
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_image(
        OUTPUTS_DIR / "feature_importance.png",
        "Peringkat kontribusi fitur pada model Random Forest.",
    )

    st.divider()

    # 4. Duplicate Sensitivity & Ablation Study
    st.markdown("### 4. Robustness Audits: Duplicate Sensitivity & Feature Ablation")
    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown("#### Duplicate Profile Sensitivity (374 vs 132)")
        st.markdown(
            """
            <div class="insight-note">
                Dataset publik berisi 374 baris dengan 132 profil fitur unik. Saat profil duplikat dihapus,
                model linear/margin (<strong>Logistic Regression 71.88%</strong>, <strong>SVM 70.31%</strong>)
                menunjukkan daya generalisasi lebih tangguh dibandingkan model berbasis pohon
                (<strong>RF/GB ~61.4%</strong>) yang lebih sensitif terhadap pola berulang.
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_image(
            OUTPUTS_DIR / "dedup_sensitivity.png",
            "Perbandingan 5-Fold CV Accuracy pada dataset penuh (374) vs profil unik (132).",
        )
        if dedup_df is not None:
            with st.expander("Lihat tabel detail audit duplikat"):
                st.dataframe(dedup_df, hide_index=True, **_width_kwargs(st.dataframe))

    with r2:
        st.markdown("#### Feature Ablation Study")
        st.markdown(
            """
            <div class="insight-note">
                Studi ablasi menguji dampak penghapusan kelompok fitur terhadap akurasi 5-Fold CV Random Forest.
                Akurasi tetap stabil di kisaran <code>90.9%–92.0%</code>, menandakan adanya sinyal yang saling
                melengkapi antar indikator fisiologis dan gaya hidup.
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_image(
            OUTPUTS_DIR / "ablation_study.png",
            "Dampak penghapusan kelompok fitur terhadap 5-Fold CV Accuracy.",
        )
        if ablation_df is not None:
            with st.expander("Lihat tabel detail studi ablasi"):
                st.dataframe(ablation_df, hide_index=True, **_width_kwargs(st.dataframe))

    # Opsional: EDA tambahan dalam expander agar bersih saat presentasi
    eda_dist = OUTPUTS_DIR / "eda_class_and_features.png"
    eda_corr = OUTPUTS_DIR / "eda_correlation_heatmap.png"
    if eda_dist.exists() or eda_corr.exists():
        st.divider()
        with st.expander("Exploratory Data Analysis (Dataset Distribution & Correlations)"):
            e1, e2 = st.columns(2, gap="large")
            with e1:
                if eda_dist.exists():
                    render_image(
                        eda_dist,
                        "Distribusi kelas target dan fitur utama pada dataset.",
                    )
            with e2:
                if eda_corr.exists():
                    render_image(
                        eda_corr,
                        "Matriks korelasi antar fitur numerik.",
                    )


def main() -> None:
    schema = load_schema()
    init_session_state(schema)

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Clinical Decision Support Prototype</div>
            <div class="hero-title">Sleep Disorder Classifier</div>
            <p class="hero-subtitle">
                Multi-class early screening assistant for <strong>None</strong>, <strong>Insomnia</strong>, and
                <strong>Sleep Apnea</strong> risk assessment powered by physiological, demographic, and lifestyle indicators.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(
        ["🩺 Screening Simulator", "📊 Model Insights & Evaluation"]
    )
    with tab1:
        render_screening_tab(schema)
    with tab2:
        render_insights_tab()


if __name__ == "__main__":
    main()
