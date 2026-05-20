"""
app.py
Human Cognitive System for Burnout Prediction
Main Streamlit entry point — navigation, home page, and model training trigger.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

from model import load_data, train_model, FEATURES, TARGET
from Prediction import show_prediction_page
from Dashboard import show_dashboard_page

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Burnout Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #1a1a2e 0%, #16213e 60%, #0f3460 100%);
    }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    [data-testid="stSidebar"] .stRadio label { font-size: 15px; }

    /* Main heading */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #e94560, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #888;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 12px;
        border: 1px solid #d0d9f0;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #e94560, #0f3460);
        color: white;
        border: none;
        border-radius: 8px;
        font-size: 15px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
        transition: opacity .2s;
    }
    .stButton>button:hover { opacity: 0.88; }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ─────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state["df"] = None
if "model_trained" not in st.session_state:
    st.session_state["model_trained"] = False


# ── Sidebar Navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Burnout Prediction")
    st.markdown("*Human Cognitive System*")
    st.divider()

    page = st.radio(
        "Navigate to",
        options=["🏠 Home & Training", "🔍 Prediction", "📊 Dashboard"],
        index=0,
    )

    st.divider()
    st.caption("Model: Random Forest Classifier")

    if st.session_state["model_trained"]:
        st.success("✅ Model is trained and ready")
    else:
        st.warning("⚠️ Model not yet trained")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – HOME & TRAINING
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home & Training":

    st.markdown('<p class="hero-title">Human Cognitive System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Burnout Prediction using Supervised Machine Learning</p>',
        unsafe_allow_html=True,
    )

    # Project Info
    with st.expander("ℹ️ About This Project", expanded=False):
        st.markdown("""
**Objective:** Predict employee / student burnout risk (Low / Medium / High)  
using behavioral and psychological features.

**Features Used:**
| Feature | Description |
|---|---|
| `sleep_hours` | Average hours of sleep per night |
| `stress_level` | Self-reported stress (1–10) |
| `screen_time` | Daily screen time in hours |
| `study_hours` | Daily study / work hours |
| `anxiety_level` | Self-reported anxiety (1–10) |

**Model:** Random Forest Classifier (n_estimators=100, supervised learning)  
**Evaluation:** Accuracy Score + Confusion Matrix  
**XAI:** Feature Importance extracted from the trained forest  
""")

    st.divider()

    # ── Step 1: Upload Dataset ─────────────────────────────────────────────────
    st.subheader("📂 Step 1 — Upload Dataset")
    uploaded = st.file_uploader(
        "Upload your burnout CSV dataset", type=["csv"], help="Must contain the required columns."
    )

    if uploaded is not None:
        try:
            df = load_data(uploaded)
            st.session_state["df"] = df
            st.success(f"✅ Dataset loaded successfully — {len(df)} rows, {len(df.columns)} columns.")

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown("**Preview (first 5 rows)**")
                st.dataframe(df.head(), use_container_width=True)
            with col2:
                st.markdown("**Column Info**")
                info_df = pd.DataFrame({
                    "Column":   df.columns,
                    "Dtype":    df.dtypes.values,
                    "Non-Null": df.notnull().sum().values,
                })
                st.dataframe(info_df, use_container_width=True)

        except ValueError as e:
            st.error(str(e))

    st.divider()

    # ── Step 2: Train Model ────────────────────────────────────────────────────
    st.subheader("⚙️ Step 2 — Train the Model")

    if st.session_state["df"] is None:
        st.info("Please upload a dataset first.")
    else:
        if st.button("🚀 Train Random Forest Model", use_container_width=True):
            with st.spinner("Training model… please wait"):
                try:
                    clf, le, X_test, y_test, acc, cm = train_model(st.session_state["df"])
                    st.session_state["model_trained"] = True

                    st.success(f"🎉 Model trained successfully! Accuracy: **{acc * 100:.2f}%**")

                    res_col1, res_col2 = st.columns(2)

                    # Accuracy metric
                    with res_col1:
                        st.metric("Test Accuracy", f"{acc * 100:.2f}%")
                        classes = le.classes_
                        st.markdown("**Class Labels (encoded order):**")
                        for i, cls in enumerate(classes):
                            st.write(f"  `{i}` → {cls}")

                    # Confusion Matrix
                    with res_col2:
                        st.markdown("**Confusion Matrix**")
                        cm_df = pd.DataFrame(
                            cm,
                            index=[f"Actual: {c}" for c in le.classes_],
                            columns=[f"Pred: {c}" for c in le.classes_],
                        )

                        fig, ax = plt.subplots(figsize=(4.5, 3.5))
                        sns.heatmap(
                            cm_df, annot=True, fmt="d", cmap="Blues",
                            linewidths=0.5, ax=ax
                        )
                        ax.set_title("Confusion Matrix", fontsize=12)
                        plt.tight_layout()

                        buf = io.BytesIO()
                        plt.savefig(buf, format="png", dpi=120)
                        buf.seek(0)
                        st.image(buf, use_container_width=True)
                        plt.close()

                    st.info(
                        "✅ Model and Label Encoder saved to disk. "
                        "Navigate to **Prediction** or **Dashboard** pages."
                    )

                except Exception as e:
                    st.error(f"Training failed: {e}")

    st.divider()

    # ── Pipeline Diagram ───────────────────────────────────────────────────────
    st.subheader("🔄 ML Pipeline Overview")
    st.markdown("""
```
CSV Dataset
    │
    ▼
Load & Clean Data  (dropna, validate columns)
    │
    ▼
Label Encode Target  (Low=0, Medium=1, High=2)
    │
    ▼
Train / Test Split  (80% train, 20% test, random_state=42)
    │
    ▼
Random Forest Classifier  (n_estimators=100)
    │
    ├─── Accuracy Score + Confusion Matrix
    │
    ├─── Feature Importance  (Explainable AI)
    │
    └─── Predict Burnout Risk (Low / Medium / High)
                │
                └─── Rule-Based Recommendation Engine
```
""")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Prediction":
    show_prediction_page()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    show_dashboard_page(st.session_state.get("df"))
