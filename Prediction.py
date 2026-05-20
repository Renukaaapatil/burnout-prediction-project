"""
Prediction.py
Human Cognitive System for Burnout Prediction
Streamlit page: user inputs → prediction → recommendations
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from model import (load_model, predict_burnout, predict_burnout_trend, generate_smart_alert, get_alert_summary, 
                   analyze_risk_factors, get_feature_recommendations, generate_health_report, format_report_for_display, FEATURES)
from recommendations import get_recommendations


def show_prediction_page():
    st.title("🧠 Burnout Risk Prediction")
    st.markdown(
        "Enter your behavioral and psychological indicators below. "
        "The system will predict your burnout risk level and provide personalised recommendations."
    )
    st.divider()

    # ── Load Model ────────────────────────────────────────────────────────────
    try:
        clf, le = load_model()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    # ── Input Form ────────────────────────────────────────────────────────────
    st.subheader("📋 Enter Your Details")

    col1, col2 = st.columns(2)

    with col1:
        sleep_hours   = st.slider("🌙 Sleep Hours (per night)",
                                  min_value=1.0, max_value=12.0, value=7.0, step=0.5)
        stress_level  = st.slider("😰 Stress Level (1 = Very Low, 10 = Extreme)",
                                  min_value=1, max_value=10, value=5)
        screen_time   = st.slider("📱 Screen Time (hours per day)",
                                  min_value=0.0, max_value=16.0, value=5.0, step=0.5)

    with col2:
        study_hours   = st.slider("📚 Study / Work Hours (per day)",
                                  min_value=0.0, max_value=16.0, value=6.0, step=0.5)
        anxiety_level = st.slider("😟 Anxiety Level (1 = Very Low, 10 = Severe)",
                                  min_value=1, max_value=10, value=4)

    st.divider()

    # ── Predict Button ────────────────────────────────────────────────────────
    if st.button("🔍 Predict Burnout Risk", use_container_width=True, type="primary"):

        input_dict = {
            "sleep_hours":   sleep_hours,
            "stress_level":  stress_level,
            "screen_time":   screen_time,
            "study_hours":   study_hours,
            "anxiety_level": anxiety_level,
        }

        label, proba_dict, stability_score = predict_burnout(clf, le, input_dict)

        # ── Risk Result ───────────────────────────────────────────────────────
        st.subheader("📊 Prediction Result")

        label_upper = label.upper()

        # Display Cognitive Stability Score prominently
        st.markdown("---")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric(
                label="🧠 Cognitive Stability Score",
                value=f"{stability_score}/100",
                delta="Higher is better" if stability_score >= 50 else "Needs attention"
            )
        with col2:
            # Color code the stability score
            if stability_score >= 70:
                st.success("🟢 Excellent cognitive stability")
            elif stability_score >= 40:
                st.warning("🟡 Moderate cognitive stability")
            else:
                st.error("🔴 Low cognitive stability - high burnout risk")
        st.markdown("---")

        # Generate and display smart alert
        alert = generate_smart_alert(label, stability_score, context="current")
        
        # Display the alert using Streamlit's appropriate method
        if alert["streamlit_method"] == "error":
            st.error(f"{alert['emoji']} {alert['title']}: {alert['message']}", icon="🚨")
        elif alert["streamlit_method"] == "warning":
            st.warning(f"{alert['emoji']} {alert['title']}: {alert['message']}", icon="⚠️")
        else:
            st.success(f"{alert['emoji']} {alert['title']}: {alert['message']}", icon="✅")
        
        # Display urgency level
        urgency_colors = {
            "emergency": "🔴",
            "immediate": "🟠", 
            "high": "�",
            "moderate": "🟠",
            "low": "🟢"
        }
        urgency_emoji = urgency_colors.get(alert["urgency"], "⚪")
        st.caption(f"{urgency_emoji} **Urgency Level**: {alert['urgency'].upper()}")

        # ── Confidence / Probability ──────────────────────────────────────────
        st.subheader("📈 Prediction Confidence")

        conf_col1, conf_col2, conf_col3 = st.columns(3)
        colour_map = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}

        for i, (risk_label, prob) in enumerate(proba_dict.items()):
            emoji = colour_map.get(risk_label.upper(), "⚪")
            col   = [conf_col1, conf_col2, conf_col3][i % 3]
            col.metric(
                label=f"{emoji} {risk_label}",
                value=f"{prob:.1f}%"
            )

        # Progress bars
        for risk_label, prob in proba_dict.items():
            st.progress(
                int(prob),
                text=f"{risk_label}: {prob:.1f}%"
            )

        # ── Risk Factor Explanation ───────────────────────────────────────────────
        st.divider()
        st.subheader("🔍 Risk Factor Explanation")
        st.markdown("*Understanding WHY this prediction happened...*")
        
        # Analyze risk factors
        with st.spinner("🔍 Analyzing risk factors..."):
            risk_analysis = analyze_risk_factors(clf, input_dict)
        
        # Display main causes
        if risk_analysis["main_causes"]:
            st.markdown("### 🎯 Main Causes")
            cause_col1, cause_col2, cause_col3 = st.columns(3)
            
            for i, cause in enumerate(risk_analysis["main_causes"][:3]):
                col = [cause_col1, cause_col2, cause_col3][i]
                with col:
                    st.metric(
                        label=f"Cause {i+1}",
                        value=cause,
                        delta="Primary Factor"
                    )
        
        # Display detailed explanations
        if risk_analysis["detailed_explanations"]:
            st.markdown("### 📋 Detailed Analysis")
            
            for exp in risk_analysis["detailed_explanations"]:
                risk_emoji = "🔴" if exp["risk_level"] == 2 else "🟡" if exp["risk_level"] == 1 else "🟢"
                
                with st.container(border=True):
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        st.markdown(f"### {risk_emoji} Rank {exp['rank']}")
                        st.markdown(f"**{exp['feature'].replace('_', ' ').title()}**")
                        st.markdown(f"Value: `{exp['user_value']}`")
                    
                    with col2:
                        st.markdown(f"**Explanation:** {exp['explanation']}")
                        
                        # Risk level indicator
                        risk_labels = {0: "No Risk", 1: "Moderate Risk", 2: "High Risk"}
                        risk_colors = {0: "green", 1: "orange", 2: "red"}
                        st.markdown(
                            f"<span style='color: {risk_colors[exp['risk_level']]}; font-weight: bold;'>"
                            f"Risk Level: {risk_labels[exp['risk_level']]}</span>",
                            unsafe_allow_html=True
                        )
        
        # Visual risk factor breakdown
        st.markdown("### 📊 Risk Factor Breakdown")
        
        # Create horizontal bar chart for risk scores
        import matplotlib.pyplot as plt
        risk_df = pd.DataFrame(risk_analysis["risk_scores"])
        if not risk_df.empty:
            risk_df = risk_df.sort_values("weighted_score", ascending=True)
            fig, ax = plt.subplots(figsize=(10, 4))
            colors = ['#e74c3c' if score > 0.1 else '#f39c12' if score > 0.05 else '#2ecc71' for score in risk_df["weighted_score"]]
            
            bars = ax.barh(risk_df["feature"].str.replace('_', ' ').str.title(), 
                          risk_df["weighted_score"], color=colors, alpha=0.7)
            
            ax.set_xlabel('Risk Contribution Score')
            ax.set_title('🔍 Risk Factor Contribution Analysis', fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for i, (bar, score) in enumerate(zip(bars, risk_df["weighted_score"])):
                if score > 0:
                    ax.text(score + 0.001, bar.get_y() + bar.get_height()/2, 
                           f'{score:.3f}', ha='left', va='center', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        # Overall risk summary
        st.markdown("### 📈 Overall Risk Assessment")
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        
        with summary_col1:
            st.metric(
                "🔴 Total Risk Factors",
                risk_analysis["summary"]["total_risky_factors"],
                delta="Need attention" if risk_analysis["summary"]["total_risky_factors"] > 2 else None
            )
        
        with summary_col2:
            st.metric(
                "⚠️ High Risk Factors", 
                risk_analysis["summary"]["high_risk_factors"]
            )
        
        with summary_col3:
            st.metric(
                "📊 Overall Risk Score",
                f"{risk_analysis['overall_risk_percentage']:.1f}%",
                delta="High" if risk_analysis['overall_risk_percentage'] > 60 else None
            )
        
        # Feature-specific recommendations
        feature_recommendations = get_feature_recommendations(risk_analysis)
        if feature_recommendations:
            st.markdown("### 🎯 Targeted Recommendations")
            
            for i, rec in enumerate(feature_recommendations, 1):
                priority_color = {"high": "red", "moderate": "orange", "low": "green"}[rec["priority"]]
                priority_emoji = {"high": "🔴", "moderate": "🟡", "low": "🟢"}[rec["priority"]]
                
                with st.container(border=True):
                    st.markdown(f"### {priority_emoji} {rec['feature']} (Priority: {rec['priority'].upper()})")
                    st.markdown(f"**Action:** {rec['action']}")
                    st.markdown(f"**Details:** {rec['detail']}")

        # ── Recommendations ───────────────────────────────────────────────────
        st.divider()
        st.subheader("💡 Personalised Recommendations")

        recs = get_recommendations(
            sleep_hours=sleep_hours,
            stress_level=stress_level,
            screen_time=screen_time,
            study_hours=study_hours,
            anxiety_level=anxiety_level,
            burnout_label=label
        )

        for rec in recs:
            with st.container(border=True):
                st.markdown(f"### {rec['icon']} {rec['title']}")
                st.write(rec["detail"])

        # ── Future Prediction (7-Day Forecast) ─────────────────────────────────────
        st.divider()
        st.subheader("🔮 7-Day Burnout Forecast")
        st.markdown("*Simulating your burnout risk trend for the next week...*")
        
        # Generate future predictions
        with st.spinner("🔮 Generating 7-day forecast..."):
            trend_data = predict_burnout_trend(clf, le, input_dict, days=7)
        
        # Create forecast visualization
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create trend chart
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Prepare data for visualization
            days = [f"Day {d['day']}" for d in trend_data]
            labels = [d['label'] for d in trend_data]
            stability_scores = [d['stability_score'] for d in trend_data]
            
            # Create subplot
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
            
            # Risk level chart
            risk_colors = {'LOW': '#2ecc71', 'MEDIUM': '#f39c12', 'HIGH': '#e74c3c'}
            risk_numeric = [{'LOW': 1, 'MEDIUM': 2, 'HIGH': 3}.get(label, 2) for label in labels]
            colors = [risk_colors.get(label, '#95a5a6') for label in labels]
            
            ax1.bar(days, risk_numeric, color=colors, alpha=0.7, edgecolor='black')
            ax1.set_ylabel('Risk Level')
            ax1.set_title('🔮 7-Day Burnout Risk Forecast', fontsize=14, fontweight='bold')
            ax1.set_ylim(0, 3.5)
            ax1.set_yticks([1, 2, 3])
            ax1.set_yticklabels(['LOW', 'MEDIUM', 'HIGH'])
            
            # Add risk labels on bars
            for i, (day, label) in enumerate(zip(days, labels)):
                ax1.text(i, risk_numeric[i] + 0.1, label, ha='center', fontweight='bold')
            
            # Cognitive stability score trend
            ax2.plot(days, stability_scores, marker='o', linewidth=2, markersize=8, 
                    color='#3498db', markerfacecolor='#2980b9')
            ax2.set_ylabel('Stability Score')
            ax2.set_title('🧠 Cognitive Stability Trend', fontsize=12)
            ax2.set_ylim(0, 100)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        with col2:
            st.markdown("### 📊 Daily Predictions")
            for day_data in trend_data:
                risk_emoji = {'LOW': '🟢', 'MEDIUM': '🟡', 'HIGH': '🔴'}.get(day_data['label'], '⚪')
                st.markdown(f"**Day {day_data['day']}**: {risk_emoji} **{day_data['label']}**")
                st.markdown(f"Stability: {day_data['stability_score']}/100")
                st.markdown("---")
        
        # Forecast insights
        st.markdown("### 📈 Forecast Insights")
        
        # Analyze trend
        risk_counts = {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0}
        for day_data in trend_data:
            label = day_data['label']
            if label in risk_counts:
                risk_counts[label] += 1
        
        avg_stability = sum(d['stability_score'] for d in trend_data) / len(trend_data)
        
        insight_col1, insight_col2, insight_col3 = st.columns(3)
        
        with insight_col1:
            st.metric(
                "🔴 High Risk Days",
                f"{risk_counts['HIGH']}/7",
                delta="⚠️ Alert" if risk_counts['HIGH'] >= 3 else None
            )
        
        with insight_col2:
            st.metric(
                "🟡 Medium Risk Days", 
                f"{risk_counts['MEDIUM']}/7"
            )
        
        with insight_col3:
            st.metric(
                "🟢 Low Risk Days",
                f"{risk_counts['LOW']}/7"
            )
        
        # Generate alerts for each day and create summary
        daily_alerts = []
        for day_data in trend_data:
            alert = generate_smart_alert(day_data['label'], day_data['stability_score'], context="forecast")
            daily_alerts.append(alert)
        
        # Get alert summary
        alert_summary = get_alert_summary(daily_alerts)
        
        # Display highest priority alert
        if alert_summary["highest_priority"]:
            main_alert = alert_summary["highest_priority"]
            if main_alert["streamlit_method"] == "error":
                st.error(f"{main_alert['emoji']} {main_alert['title']}: {main_alert['message']}", icon="🚨")
            elif main_alert["streamlit_method"] == "warning":
                st.warning(f"{main_alert['emoji']} {main_alert['title']}: {main_alert['message']}", icon="⚠️")
            else:
                st.success(f"{main_alert['emoji']} {main_alert['title']}: {main_alert['message']}", icon="✅")
        
        # Enhanced trend analysis using alert system
        if alert_summary["critical"] >= 4:
            st.error("🚨 **CRITICAL FORECAST**: Multiple critical alerts detected! Emergency intervention recommended!")
        elif alert_summary["critical"] >= 2:
            st.warning("⚠️ **HIGH-RISK FORECAST**: Multiple critical alerts. Immediate preventive measures needed!")
        elif alert_summary["warning"] >= 4:
            st.warning("🟡 **CAUTIONARY FORECAST**: Predominantly warning alerts. Close monitoring required.")
        else:
            st.success("✅ **STABLE FORECAST**: Mostly stable alerts. Maintain current healthy practices.")
        
        # Alert summary metrics
        alert_col1, alert_col2, alert_col3 = st.columns(3)
        with alert_col1:
            st.metric("🚨 Critical Alerts", f"{alert_summary['critical']}/7")
        with alert_col2:
            st.metric("⚠️ Warning Alerts", f"{alert_summary['warning']}/7")
        with alert_col3:
            st.metric("✅ Stable Alerts", f"{alert_summary['stable']}/7")
        
        st.info(f"📊 **Average Cognitive Stability**: {avg_stability:.1f}/100 over the next 7 days")
        
        # Show top recommendations from highest priority alert
        if alert_summary["highest_priority"] and alert_summary["highest_priority"]["recommendations"]:
            st.markdown("### 🎯 Priority Recommendations")
            top_alert = alert_summary["highest_priority"]
            for i, rec in enumerate(top_alert["recommendations"][:3], 1):
                st.markdown(f"{i}. {rec}")

        # ── Personal Health Report ───────────────────────────────────────────────────
        st.divider()
        st.subheader("📋 Personal Health Report")
        st.markdown("*Professional PDF-style cognitive health assessment...*")
        
        # Generate comprehensive health report
        with st.spinner("📋 Generating professional health report..."):
            # Prepare prediction result for report
            prediction_result = {
                "label": label,
                "probabilities": proba_dict,
                "stability_score": stability_score
            }
            
            # Generate forecast summary if available
            forecast_summary = None
            if 'trend_data' in locals():
                critical_days = sum(1 for day in trend_data if day['label'] == 'HIGH')
                forecast_summary = {
                    "critical_days": critical_days,
                    "improving": critical_days < 2,
                    "stable": critical_days == 2
                }
            
            # Generate health report
            report = generate_health_report(
                user_input=input_dict,
                prediction_result=prediction_result,
                risk_analysis=risk_analysis,
                future_forecast=forecast_summary
            )
            
            report_html = format_report_for_display(report)
            
            st.markdown(report_html, unsafe_allow_html=True)
            
            # Add download button for report
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                # Create downloadable HTML content
                download_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Personal Health Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
        .container {{ max-width: 800px; margin: 0 auto; padding: 20px; background: white; border: 1px solid #ddd; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .header {{ text-align: center; border-bottom: 3px solid #3498db; padding-bottom: 20px; margin-bottom: 30px; }}
        .header h1 {{ color: #2c3e50; margin: 0; font-size: 28px; }}
        .header h2 {{ color: #7f8c8d; margin: 5px 0; font-size: 16px; font-weight: normal; }}
        .header p {{ color: #95a5a6; margin: 10px 0; font-size: 14px; }}
        .assessment {{ margin-bottom: 30px; padding: 20px; background: #f8f9fa; border-radius: 8px; }}
        .assessment h3 {{ color: #2c3e50; margin-top: 0; }}
        .metrics {{ display: flex; justify-content: space-between; align-items: center; margin: 20px 0; }}
        .metric {{ text-align: center; }}
        .metric-value {{ font-size: 24px; font-weight: bold; }}
        .metric-label {{ color: #7f8c8d; font-size: 14px; }}
        .urgency {{ background: {report['assessment']['risk_color']}; color: white; padding: 10px; border-radius: 5px; text-align: center; font-weight: bold; }}
        .section {{ margin-bottom: 30px; }}
        .section h3 {{ color: #2c3e50; border-bottom: 2px solid #e74c3c; padding-bottom: 5px; }}
        .issue {{ margin: 15px 0; padding: 15px; border-left: 4px solid #e74c3c; background: #fdf2f2; }}
        .issue-title {{ font-weight: bold; color: #2c3e50; margin-bottom: 5px; }}
        .issue-value {{ color: #7f8c8d; margin-bottom: 5px; }}
        .recommendations h3 {{ color: #2c3e50; border-bottom: 2px solid #27ae60; padding-bottom: 5px; }}
        .recommendation {{ margin: 15px 0; padding: 15px; border-left: 4px solid #27ae60; background: #f0f8f0; }}
        .recommendation-title {{ font-weight: bold; color: #2c3e50; margin-bottom: 5px; }}
        .recommendation-category {{ color: #7f8c8d; font-size: 12px; margin-bottom: 5px; }}
        .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; text-align: center; }}
        .footer p {{ color: #95a5a6; font-size: 12px; margin: 5px 0; }}
        @media print {{ body {{ background: white; }} .container {{ box-shadow: none; border: 1px solid #000; }} }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{report['header']['title']}</h1>
            <h2>{report['header']['subtitle']}</h2>
            <p>Date: {report['header']['date']} | Report ID: {report['header']['report_id']}</p>
        </div>
        
        <div class="assessment">
            <h3>Risk Assessment</h3>
            <div class="metrics">
                <div class="metric">
                    <div class="metric-value" style="color: {report['assessment']['risk_color']};">{report['assessment']['risk_emoji']} {report['assessment']['risk_level']}</div>
                    <div class="metric-label">Risk Level</div>
                </div>
                <div class="metric">
                    <div class="metric-value" style="color: #3498db;">{report['assessment']['stability_score']}</div>
                    <div class="metric-label">Stability Score</div>
                </div>
                <div class="metric">
                    <div class="metric-value" style="color: #27ae60;">{report['assessment']['confidence']}</div>
                    <div class="metric-label">Confidence</div>
                </div>
            </div>
            <div class="urgency">{report['assessment']['urgency']}</div>
        </div>
        
        <div class="section">
            <h3>Identified Issues</h3>
    """
                
                # Add issues to download HTML
                for issue in report["issues"]:
                    severity_color = {"High": "#e74c3c", "Moderate": "#f39c12", "Low": "#f39c12"}[issue["severity"]]
                    download_html += f"""
            <div class="issue" style="border-left-color: {severity_color};">
                <div class="issue-title">{issue['title']} (Severity: {issue['severity']})</div>
                <div class="issue-value">Current Value: {issue['value']}</div>
                <div>{issue['description']}</div>
            </div>
    """
                
                download_html += """
        </div>
        
        <div class="recommendations">
            <h3>Recommendations</h3>
    """
                
                # Add recommendations to download HTML
                for suggestion in report["suggestions"]:
                    priority_color = {"HIGH": "#e74c3c", "MODERATE": "#f39c12", "LOW": "#27ae60"}[suggestion["priority"]]
                    download_html += f"""
            <div class="recommendation" style="border-left-color: {priority_color};">
                <div class="recommendation-title">{suggestion['action']} (Priority: {suggestion['priority']})</div>
                <div class="recommendation-category">Category: {suggestion['category']}</div>
                <div>{suggestion['detail']}</div>
            </div>
    """
                
                download_html += f"""
        </div>
        
        <div class="footer">
            <p><strong>Disclaimer:</strong> {report['footer']['disclaimer']}</p>
            <p><strong>Next Assessment:</strong> {report['footer']['next_assessment']}</p>
            <p><strong>Generated by:</strong> {report['header']['generated_by']}</p>
        </div>
    </div>
</body>
</html>
    """
                
                st.download_button(
                    label="Download Report",
                    data=download_html,
                    file_name=f"health_report_{report['header']['report_id']}.html",
                    mime="text/html",
                    use_container_width=True,
                    type="primary"
                )

        # ── Input Summary ─────────────────────────────────────────────────────
        with st.expander("🔎 View Input Summary"):
            summary_df = pd.DataFrame([input_dict]).T.rename(
                columns={0: "Your Value"}
            )
            st.dataframe(summary_df, use_container_width=True)
