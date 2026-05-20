"""
Dashboard.py
Human Cognitive System for Burnout Prediction
Streamlit page: visual analytics, EDA, and feature importance
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from model import load_model, get_feature_importance, FEATURES, TARGET


def show_dashboard_page(df: pd.DataFrame):
    st.title("📊 Analytics Dashboard")
    st.markdown(
        "Visual analytics of the burnout dataset and model insights. "
        "All charts are interactive — hover, zoom, and click to explore."
    )
    st.divider()

    if df is None or df.empty:
        st.warning("No dataset loaded. Please upload a CSV on the Home page first.")
        return

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    st.subheader("📌 Dataset Overview")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Records",    len(df))
    k2.metric("Avg Sleep (hrs)",  f"{df['sleep_hours'].mean():.1f}")
    k3.metric("Avg Stress",       f"{df['stress_level'].mean():.1f}")
    k4.metric("Avg Screen Time",  f"{df['screen_time'].mean():.1f}")
    k5.metric("Avg Anxiety",      f"{df['anxiety_level'].mean():.1f}")

    st.divider()

    # ── Burnout Distribution – Pie Chart ──────────────────────────────────────
    st.subheader("🥧 Burnout Risk Distribution")

    burnout_counts = df[TARGET].value_counts().reset_index()
    burnout_counts.columns = ["Burnout Risk", "Count"]

    colour_map = {
        "Low":    "#2ecc71",
        "Medium": "#f39c12",
        "High":   "#e74c3c",
    }

    fig_pie = px.pie(
        burnout_counts,
        names="Burnout Risk",
        values="Count",
        color="Burnout Risk",
        color_discrete_map=colour_map,
        title="Distribution of Burnout Risk Levels",
        hole=0.35,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(showlegend=True, margin=dict(t=60, b=20, l=20, r=20))
    st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()

    # ── Stress vs Sleep – Scatter Plot ────────────────────────────────────────
    st.subheader("📉 Stress Level vs Sleep Hours")

    fig_scatter = px.scatter(
        df,
        x="sleep_hours",
        y="stress_level",
        color=TARGET,
        color_discrete_map=colour_map,
        size="screen_time",
        hover_data=["anxiety_level", "study_hours"],
        title="Stress Level vs Sleep Hours (bubble size = screen time)",
        labels={
            "sleep_hours":  "Sleep Hours",
            "stress_level": "Stress Level",
            TARGET:          "Burnout Risk",
        },
        opacity=0.75,
    )
    fig_scatter.update_layout(margin=dict(t=60, b=40, l=40, r=20))
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # ── Average Feature Values by Risk Level – Grouped Bar ───────────────────
    st.subheader("📊 Average Feature Values by Burnout Risk Level")

    avg_df = df.groupby(TARGET)[FEATURES].mean().reset_index()
    avg_melted = avg_df.melt(id_vars=TARGET, var_name="Feature", value_name="Average Value")

    fig_bar = px.bar(
        avg_melted,
        x="Feature",
        y="Average Value",
        color=TARGET,
        barmode="group",
        color_discrete_map=colour_map,
        title="Mean Feature Values per Burnout Risk Category",
        labels={"Average Value": "Mean Value", TARGET: "Burnout Risk"},
    )
    fig_bar.update_layout(margin=dict(t=60, b=40, l=40, r=20))
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Feature Importance – Explainable AI ──────────────────────────────────
    st.subheader("🤖 Explainable AI – Feature Importance")
    st.markdown(
        "The bar chart below shows which features the RandomForest model "
        "considers most important when predicting burnout risk. "
        "Higher importance = greater influence on the prediction."
    )

    try:
        clf, _ = load_model()
        imp_df = get_feature_importance(clf)

        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="RdYlGn_r",
            title="Random Forest – Feature Importance Scores",
            labels={"Importance": "Importance Score", "Feature": "Feature"},
        )
        fig_imp.update_layout(
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False,
            margin=dict(t=60, b=40, l=120, r=20),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        with st.expander("📋 Feature Importance Table"):
            st.dataframe(imp_df, use_container_width=True)

    except FileNotFoundError:
        st.info("ℹ️ Train the model first (Home → Model Training) to view feature importance.")

    st.divider()

    # ── Correlation Heatmap ───────────────────────────────────────────────────
    st.subheader("🔥 Feature Correlation Heatmap")

    numeric_df = df[FEATURES].copy()
    corr = numeric_df.corr().round(2)

    fig_heatmap = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=corr.values,
            texttemplate="%{text}",
            showscale=True,
        )
    )
    fig_heatmap.update_layout(
        title="Correlation Matrix of Input Features",
        margin=dict(t=60, b=40, l=100, r=20),
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

    st.divider()

    # ── Raw Data Table ────────────────────────────────────────────────────────
    with st.expander("📂 View Raw Dataset"):
        st.dataframe(df, use_container_width=True, height=350)
