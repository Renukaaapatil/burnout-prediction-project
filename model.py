"""
model.py
Human Cognitive System for Burnout Prediction
Handles: data loading, preprocessing, training, and evaluation
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix

# ── Constants ────────────────────────────────────────────────────────────────
MODEL_PATH       = "burnout_model.pkl"
ENCODER_PATH     = "label_encoder.pkl"
FEATURES         = ["sleep_hours", "stress_level", "screen_time",
                    "study_hours", "anxiety_level"]
TARGET           = "burnout_risk"


# ── Data Loading ─────────────────────────────────────────────────────────────
def load_data(csv_path: str) -> pd.DataFrame:
    """Load CSV, drop rows with missing values, return clean DataFrame."""
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)

    # Validate required columns
    required = FEATURES + [TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}\n"
            f"Available columns: {list(df.columns)}"
        )

    return df


# ── Model Training ────────────────────────────────────────────────────────────
def train_model(df: pd.DataFrame):
    """
    Encode target, split data, train RandomForestClassifier.
    Returns: model, label_encoder, X_test, y_test, accuracy, conf_matrix
    """
    le = LabelEncoder()
    df = df.copy()
    df[TARGET] = le.fit_transform(df[TARGET])   # Low=0, Medium=1, High=2 (sorted)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)

    # Persist model + encoder
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    return clf, le, X_test, y_test, acc, cm


# ── Model Loading ─────────────────────────────────────────────────────────────
def load_model():
    """Load persisted model and encoder. Raises FileNotFoundError if missing."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Please train the model first via the "
            "'Model Training' page."
        )
    if not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError(
            "Label encoder not found. Please retrain the model."
        )
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    return clf, le


# ── Feature Importance ────────────────────────────────────────────────────────
def get_feature_importance(clf: RandomForestClassifier) -> pd.DataFrame:
    """Return a DataFrame of feature importances sorted descending."""
    importance_df = pd.DataFrame({
        "Feature":    FEATURES,
        "Importance": clf.feature_importances_
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    return importance_df


# ── Cognitive Stability Score ───────────────────────────────────────────────────
def calculate_cognitive_stability_score(proba_dict: dict) -> int:
    """
    Convert prediction probabilities into a cognitive stability score (0-100).
    Higher score = more stable (less burnout risk).
    Formula: score = int((1 - max(proba)) * 100)
    
    Args:
        proba_dict: Dictionary of {class_name: probability} where probabilities sum to 1.0
    
    Returns:
        int: Cognitive stability score from 0-100
    """
    # Convert percentages back to probabilities if needed
    max_proba = max(proba_dict.values()) / 100.0 if max(proba_dict.values()) > 1 else max(proba_dict.values())
    stability_score = int((1 - max_proba) * 100)
    return stability_score


# ── Smart Alert System ────────────────────────────────────────────────────────
def generate_smart_alert(burnout_label: str, stability_score: int, context: str = "current") -> dict:
    """
    Generate smart alerts based on burnout risk level and stability score.
    
    Args:
        burnout_label: Predicted burnout risk level (LOW, MEDIUM, HIGH)
        stability_score: Cognitive stability score (0-100)
        context: Context of the alert ("current", "forecast", "trend")
    
    Returns:
        dict: Alert configuration with type, message, color, and recommendations
    """
    label_upper = burnout_label.upper()
    
    if label_upper == "HIGH":
        alert_config = {
            "type": "critical",
            "emoji": "🚨",
            "title": "CRITICAL ALERT",
            "message": "High burnout risk detected! Immediate attention required.",
            "color": "#e74c3c",
            "streamlit_method": "error",
            "urgency": "immediate",
            "recommendations": [
                "Take immediate break from work/study",
                "Consult healthcare professional",
                "Practice stress reduction techniques",
                "Ensure adequate sleep tonight"
            ]
        }
        
        # Enhanced critical messages based on stability score
        if stability_score < 20:
            alert_config["message"] = "EXTREME BURNOUT RISK! Emergency intervention needed!"
            alert_config["urgency"] = "emergency"
        elif stability_score < 35:
            alert_config["message"] = "Severe burnout risk detected! Urgent action required!"
    
    elif label_upper == "MEDIUM":
        alert_config = {
            "type": "warning",
            "emoji": "⚠️",
            "title": "WARNING",
            "message": "Medium burnout risk. Monitor your condition closely.",
            "color": "#f39c12",
            "streamlit_method": "warning",
            "urgency": "moderate",
            "recommendations": [
                "Reduce workload if possible",
                "Take regular breaks",
                "Practice relaxation techniques",
                "Monitor stress levels daily"
            ]
        }
        
        # Enhanced warning messages based on stability score
        if stability_score < 40:
            alert_config["message"] = "Elevated burnout risk! Preventive measures recommended!"
            alert_config["urgency"] = "high"
        elif stability_score > 60:
            alert_config["message"] = "Moderate burnout risk. Stay vigilant."
    
    else:  # LOW
        alert_config = {
            "type": "stable",
            "emoji": "✅",
            "title": "STABLE",
            "message": "Low burnout risk. Maintain healthy habits.",
            "color": "#2ecc71",
            "streamlit_method": "success",
            "urgency": "low",
            "recommendations": [
                "Continue current healthy routine",
                "Regular self-monitoring",
                "Maintain work-life balance",
                "Stay physically active"
            ]
        }
        
        # Enhanced stable messages based on stability score
        if stability_score > 80:
            alert_config["message"] = "Excellent cognitive stability! Keep up the great work!"
            alert_config["title"] = "EXCELLENT"
    
    # Context-specific modifications
    if context == "forecast":
        alert_config["message"] = f"Forecast: {alert_config['message']}"
        alert_config["title"] = f"FORECAST {alert_config['title']}"
    elif context == "trend":
        alert_config["message"] = f"Trend Analysis: {alert_config['message']}"
        alert_config["title"] = f"TREND {alert_config['title']}"
    
    return alert_config


def get_alert_summary(alerts: list) -> dict:
    """
    Generate summary statistics from multiple alerts.
    
    Args:
        alerts: List of alert dictionaries
    
    Returns:
        dict: Summary with counts and highest priority alert
    """
    if not alerts:
        return {"total": 0, "critical": 0, "warning": 0, "stable": 0, "highest_priority": None}
    
    summary = {
        "total": len(alerts),
        "critical": sum(1 for a in alerts if a["type"] == "critical"),
        "warning": sum(1 for a in alerts if a["type"] == "warning"),
        "stable": sum(1 for a in alerts if a["type"] == "stable")
    }
    
    # Determine highest priority alert
    priority_order = {"critical": 3, "warning": 2, "stable": 1}
    highest_priority = max(alerts, key=lambda a: priority_order[a["type"]])
    summary["highest_priority"] = highest_priority
    
    return summary


# ── Risk Factor Explanation ─────────────────────────────────────────────────────
def analyze_risk_factors(clf, user_input: dict, top_n: int = 3) -> dict:
    """
    Analyze and explain why the prediction happened using feature importance + user input.
    
    Args:
        clf: Trained Random Forest model
        user_input: User's feature values dict
        top_n: Number of top risk factors to return
    
    Returns:
        dict: Risk factor analysis with main causes, contributing factors, and explanations
    """
    # Get feature importance from the model
    feature_importance_df = get_feature_importance(clf)
    
    # Define healthy/bad thresholds for each feature
    feature_thresholds = {
        "sleep_hours": {"good": 7.0, "moderate": 5.0, "bad": 3.0, "direction": "low"},
        "stress_level": {"good": 3.0, "moderate": 6.0, "bad": 8.0, "direction": "high"},
        "screen_time": {"good": 4.0, "moderate": 8.0, "bad": 12.0, "direction": "high"},
        "study_hours": {"good": 6.0, "moderate": 10.0, "bad": 14.0, "direction": "high"},
        "anxiety_level": {"good": 3.0, "moderate": 6.0, "bad": 8.0, "direction": "high"}
    }
    
    # Calculate risk scores for each feature
    risk_scores = []
    for feature in FEATURES:
        importance = feature_importance_df[feature_importance_df["Feature"] == feature]["Importance"].iloc[0]
        user_value = user_input[feature]
        thresholds = feature_thresholds[feature]
        direction = thresholds["direction"]
        
        # Calculate risk level based on user value vs thresholds
        if direction == "low":
            if user_value >= thresholds["good"]:
                risk_level = 0  # No risk
            elif user_value >= thresholds["moderate"]:
                risk_level = 1  # Moderate risk
            else:
                risk_level = 2  # High risk
        else:  # direction == "high"
            if user_value <= thresholds["good"]:
                risk_level = 0  # No risk
            elif user_value <= thresholds["moderate"]:
                risk_level = 1  # Moderate risk
            else:
                risk_level = 2  # High risk
        
        # Calculate weighted risk score (importance * risk_level)
        weighted_score = importance * risk_level
        
        risk_scores.append({
            "feature": feature,
            "user_value": user_value,
            "importance": importance,
            "risk_level": risk_level,
            "weighted_score": weighted_score,
            "thresholds": thresholds
        })
    
    # Sort by weighted score (highest risk contribution first)
    risk_scores.sort(key=lambda x: x["weighted_score"], reverse=True)
    
    # Generate explanations for top risk factors
    top_risk_factors = risk_scores[:top_n]
    explanations = []
    
    for i, factor in enumerate(top_risk_factors):
        if factor["risk_level"] == 0:
            continue  # Skip non-risky factors
            
        feature = factor["feature"]
        user_value = factor["user_value"]
        thresholds = factor["thresholds"]
        direction = thresholds["direction"]
        
        # Generate specific explanation
        if feature == "sleep_hours":
            if user_value < 3:
                explanation = f"Severely low sleep ({user_value}h) - Critical for recovery"
            elif user_value < 5:
                explanation = f"Low sleep ({user_value}h) - Impairs cognitive function"
            else:
                explanation = f"Insufficient sleep ({user_value}h) - Below recommended 7-9h"
        elif feature == "stress_level":
            if user_value >= 8:
                explanation = f"Very high stress ({user_value}/10) - Overwhelms coping mechanisms"
            elif user_value >= 6:
                explanation = f"High stress ({user_value}/10) - Chronic stress effects"
            else:
                explanation = f"Elevated stress ({user_value}/10) - Above healthy levels"
        elif feature == "screen_time":
            if user_value >= 12:
                explanation = f"Excessive screen time ({user_value}h) - Digital burnout risk"
            elif user_value >= 8:
                explanation = f"High screen time ({user_value}h) - Eye strain and mental fatigue"
            else:
                explanation = f"Moderate screen time ({user_value}h) - Consider breaks"
        elif feature == "study_hours":
            if user_value >= 14:
                explanation = f"Extreme study/work hours ({user_value}h) - Cognitive overload"
            elif user_value >= 10:
                explanation = f"High study/work hours ({user_value}h) - Mental exhaustion risk"
            else:
                explanation = f"Extended study/work ({user_value}h) - Balance needed"
        elif feature == "anxiety_level":
            if user_value >= 8:
                explanation = f"Severe anxiety ({user_value}/10) - Interferes with daily function"
            elif user_value >= 6:
                explanation = f"High anxiety ({user_value}/10) - Affects sleep and focus"
            else:
                explanation = f"Elevated anxiety ({user_value}/10) - Monitor closely"
        
        explanations.append({
            "rank": i + 1,
            "feature": feature,
            "explanation": explanation,
            "user_value": user_value,
            "risk_level": factor["risk_level"],
            "importance": factor["importance"],
            "weighted_score": factor["weighted_score"]
        })
    
    # Generate main cause summary
    main_causes = []
    for exp in explanations:
        main_causes.append(exp["feature"].replace("_", " ").title())
    
    # Calculate overall risk assessment
    total_weighted_score = sum(f["weighted_score"] for f in risk_scores)
    max_possible_score = sum(f["importance"] * 2 for f in risk_scores)  # Max risk level = 2
    overall_risk_percentage = (total_weighted_score / max_possible_score) * 100 if max_possible_score > 0 else 0
    
    return {
        "main_causes": main_causes[:3],
        "detailed_explanations": explanations,
        "risk_scores": risk_scores,
        "overall_risk_percentage": overall_risk_percentage,
        "summary": {
            "total_risky_factors": len([f for f in risk_scores if f["risk_level"] > 0]),
            "high_risk_factors": len([f for f in risk_scores if f["risk_level"] == 2]),
            "moderate_risk_factors": len([f for f in risk_scores if f["risk_level"] == 1])
        }
    }


def get_feature_recommendations(risk_analysis: dict) -> list:
    """
    Generate actionable recommendations based on risk analysis.
    
    Args:
        risk_analysis: Risk analysis dictionary from analyze_risk_factors
    
    Returns:
        list: List of recommendation dictionaries
    """
    
    recommendations = []
    
    # Handle both detailed_explanations and risk_scores
    if "detailed_explanations" in risk_analysis:
        for explanation in risk_analysis["detailed_explanations"]:
            feature = explanation["feature"]
            user_value = explanation["user_value"]
            
            if feature == "sleep_hours":
                if user_value < 5:
                    recommendations.append({
                        "priority": "high",
                        "feature": "Sleep",
                        "action": "Increase sleep to 7-9 hours immediately",
                        "detail": "Your current sleep is critically low. Prioritize sleep tonight.",
                        "category": "Sleep"
                    })
                elif user_value < 7:
                    recommendations.append({
                        "priority": "moderate",
                        "feature": "Sleep",
                        "action": "Increase sleep to 7-9 hours",
                        "detail": "Your sleep is below optimal levels. Aim for 7-9 hours nightly.",
                        "category": "Sleep"
                    })
            
            elif feature == "study_hours":
                if user_value > 10:
                    recommendations.append({
                        "priority": "high",
                        "feature": "Study Hours",
                        "action": "Reduce study/work hours to 8-10 hours",
                        "detail": "Your study hours are excessive and may lead to burnout.",
                        "category": "Work-Life Balance"
                    })
                elif user_value > 8:
                    recommendations.append({
                        "priority": "moderate",
                        "feature": "Study Hours",
                        "action": "Optimize study/work schedule",
                        "detail": "Your study hours are on the higher side. Include regular breaks.",
                        "category": "Work-Life Balance"
                    })
            
            elif feature == "screen_time":
                if user_value > 8:
                    recommendations.append({
                        "priority": "moderate",
                        "feature": "Screen Time",
                        "action": "Optimize screen usage",
                        "detail": "Your screen time is high. Use blue light filters and take regular breaks.",
                        "category": "Screen Time Management"
                    })
            
            elif feature == "stress_level":
                if user_value > 7:
                    recommendations.append({
                        "priority": "high",
                        "feature": "Stress Level",
                        "action": "Implement stress management techniques",
                        "detail": "Your stress level is high. Practice meditation, exercise, or seek support.",
                        "category": "Stress Management"
                    })
                elif user_value > 5:
                    recommendations.append({
                        "priority": "moderate",
                        "feature": "Stress Level",
                        "action": "Practice stress reduction",
                        "detail": "Your stress level is elevated. Consider relaxation techniques.",
                        "category": "Stress Management"
                    })
            
            elif feature == "anxiety_level":
                if user_value > 7:
                    recommendations.append({
                        "priority": "high",
                        "feature": "Anxiety Level",
                        "action": "Seek anxiety management support",
                        "detail": "Your anxiety level is concerning. Consider professional help.",
                        "category": "Mental Health"
                    })
                elif user_value > 5:
                    recommendations.append({
                        "priority": "moderate",
                        "feature": "Anxiety Level",
                        "action": "Practice anxiety reduction techniques",
                        "detail": "Your anxiety level is elevated. Try breathing exercises and mindfulness.",
                        "category": "Mental Health"
                    })
    else:
        # Generate basic recommendations from risk_scores
        if "risk_scores" in risk_analysis:
            for score in risk_analysis["risk_scores"]:
                feature = score["feature"]
                weighted_score = score["weighted_score"]
                
                if weighted_score > 0.1:
                    priority = "high"
                elif weighted_score > 0.05:
                    priority = "moderate"
                else:
                    priority = "low"
                
                if feature == "sleep_hours":
                    recommendations.append({
                        "priority": priority,
                        "feature": "Sleep",
                        "action": "Optimize sleep schedule",
                        "detail": "Your sleep patterns need attention for better cognitive health.",
                        "category": "Sleep"
                    })
                elif feature == "study_hours":
                    recommendations.append({
                        "priority": priority,
                        "feature": "Study Hours",
                        "action": "Balance study/work time",
                        "detail": "Consider adjusting your study schedule for better work-life balance.",
                        "category": "Work-Life Balance"
                    })
                elif feature == "screen_time":
                    recommendations.append({
                        "priority": priority,
                        "feature": "Screen Time",
                        "action": "Manage screen time",
                        "detail": "Reduce screen exposure and take regular breaks.",
                        "category": "Screen Time Management"
                    })
                elif feature == "stress_level":
                    recommendations.append({
                        "priority": priority,
                        "feature": "Stress Level",
                        "action": "Practice stress management",
                        "detail": "Implement stress reduction techniques for better mental health.",
                        "category": "Stress Management"
                    })
                elif feature == "anxiety_level":
                    recommendations.append({
                        "priority": priority,
                        "feature": "Anxiety Level",
                        "action": "Manage anxiety",
                        "detail": "Practice anxiety reduction techniques for better mental well-being.",
                        "category": "Mental Health"
                    })
    
    # Sort by priority and return top recommendations
    recommendations.sort(key=lambda x: {"high": 3, "moderate": 2, "low": 1}[x["priority"]], reverse=True)
    return recommendations[:3]


# ── Personal Health Report ─────────────────────────────────────────────────────
def generate_health_report(user_input: dict, prediction_result: dict, risk_analysis: dict, 
                       future_forecast: dict = None) -> dict:
    """
    Generate a professional PDF-style health report.
    
    Args:
        user_input: User's feature values dict
        prediction_result: Prediction results (label, probabilities, stability_score)
        risk_analysis: Risk factor analysis results
        future_forecast: Optional 7-day forecast results
    
    Returns:
        dict: Formatted health report data
    """
    from datetime import datetime
    
    # Extract prediction data
    label = prediction_result["label"]
    proba_dict = prediction_result["probabilities"]
    stability_score = prediction_result["stability_score"]
    
    # Generate report header
    report_date = datetime.now().strftime("%B %d, %Y")
    report_id = f"BR-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    # Determine risk level styling
    risk_config = {
        "HIGH": {
            "color": "#e74c3c",
            "emoji": "🔴",
            "status": "High Risk",
            "urgency": "Immediate Attention Required"
        },
        "MEDIUM": {
            "color": "#f39c12", 
            "emoji": "🟡",
            "status": "Medium Risk",
            "urgency": "Monitoring Recommended"
        },
        "LOW": {
            "color": "#2ecc71",
            "emoji": "🟢", 
            "status": "Low Risk",
            "urgency": "Maintain Healthy Habits"
        }
    }
    
    current_risk = risk_config.get(label.upper(), risk_config["MEDIUM"])
    
    # Extract main issues from risk analysis
    issues = []
    if "detailed_explanations" in risk_analysis:
        for exp in risk_analysis["detailed_explanations"][:3]:
            issues.append({
                "title": exp["feature"].replace("_", " ").title(),
                "description": exp["explanation"],
                "severity": "High" if exp["risk_level"] == 2 else "Moderate" if exp["risk_level"] == 1 else "Low",
                "value": exp["user_value"]
            })
    else:
        # Create issues from risk_scores if detailed_explanations not available
        if "risk_scores" in risk_analysis:
            for score in risk_analysis["risk_scores"][:3]:
                severity = "High" if score["weighted_score"] > 0.1 else "Moderate" if score["weighted_score"] > 0.05 else "Low"
                issues.append({
                    "title": score["feature"].replace("_", " ").title(),
                    "description": f"Risk factor with score {score['weighted_score']:.3f}",
                    "severity": severity,
                    "value": "N/A"
                })
    
    # Generate suggestions from recommendations
    suggestions = []
    feature_recommendations = get_feature_recommendations(risk_analysis)
    
    for rec in feature_recommendations:
        suggestions.append({
            "action": rec["action"],
            "detail": rec["detail"],
            "priority": rec["priority"].upper(),
            "category": rec["feature"]
        })
    
    # Add general suggestions if needed
    if len(suggestions) < 3:
        general_suggestions = [
            "Maintain regular sleep schedule (7-9 hours)",
            "Practice stress management techniques daily",
            "Take regular breaks from screen time",
            "Engage in physical activity"
        ]
        for i, gen_sug in enumerate(general_suggestions[:3-len(suggestions)]):
            suggestions.append({
                "action": gen_sug,
                "detail": "General wellness recommendation",
                "priority": "MODERATE",
                "category": "General"
            })
    
    # Create summary metrics
    summary_metrics = {
        "overall_risk": current_risk["status"],
        "stability_score": f"{stability_score}/100",
        "confidence": f"{proba_dict[label]:.1f}%",
        "risk_factors_count": risk_analysis["summary"]["total_risky_factors"],
        "high_risk_factors": risk_analysis["summary"]["high_risk_factors"]
    }
    
    # Add forecast summary if available
    forecast_summary = None
    if future_forecast:
        forecast_summary = {
            "trend": "Improving" if future_forecast.get("improving", False) else "Stable" if future_forecast.get("stable", False) else "Declining",
            "critical_days": future_forecast.get("critical_days", 0),
            "recommendation": "Continue monitoring" if future_forecast.get("critical_days", 0) < 3 else "Intervention needed"
        }
    
    # Compile complete report
    health_report = {
        "header": {
            "title": "User Cognitive Health Report",
            "subtitle": "Burnout Risk Assessment & Analysis",
            "date": report_date,
            "report_id": report_id,
            "generated_by": "Human Cognitive System"
        },
        "assessment": {
            "risk_level": current_risk["status"],
            "risk_color": current_risk["color"],
            "risk_emoji": current_risk["emoji"],
            "urgency": current_risk["urgency"],
            "stability_score": f"{stability_score}/100",
            "confidence": f"{proba_dict[label]:.1f}%"
        },
        "summary_metrics": summary_metrics,
        "issues": issues,
        "suggestions": suggestions,
        "risk_breakdown": {
            "probabilities": proba_dict,
            "main_factors": risk_analysis.get("main_causes", ["No main causes available"]),
            "overall_risk_percentage": f"{risk_analysis['overall_risk_percentage']:.1f}%"
        },
        "forecast": forecast_summary,
        "footer": {
            "disclaimer": "This report is generated by an AI system and should not replace professional medical advice. Please consult healthcare professionals for medical concerns.",
            "next_assessment": "Recommended follow-up assessment in 1-2 weeks",
            "contact": "For support, please contact your healthcare provider"
        }
    }
    
    return health_report


def format_report_for_display(report: dict) -> str:
    """
    Format health report for display in Streamlit
    
    Args:
        report: Health report dictionary from generate_health_report
    
    Returns:
        str: Formatted HTML for display
    """
    
    # Build completely clean single-line HTML
    html = f"<div style='font-family:Segoe UI,Tahoma,Geneva,Verdana,sans-serif;max-width:800px;margin:0 auto;padding:20px;background:white;border:1px solid #ddd;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,0.1)'><div style='text-align:center;border-bottom:3px solid #3498db;padding-bottom:20px;margin-bottom:30px'><h1 style='color:#2c3e50;margin:0;font-size:28px'>{report['header']['title']}</h1><h2 style='color:#7f8c8d;margin:5px 0;font-size:16px;font-weight:normal'>{report['header']['subtitle']}</h2><p style='color:#95a5a6;margin:10px 0;font-size:14px'>Date: {report['header']['date']} | Report ID: {report['header']['report_id']}</p></div><div style='margin-bottom:30px;padding:20px;background:#f8f9fa;border-radius:8px'><h3 style='color:#2c3e50;margin-top:0'>Risk Assessment</h3><div style='display:flex;justify-content:space-between;align-items:center;margin:20px 0'><div style='text-align:center'><div style='font-size:24px;font-weight:bold;color:{report['assessment']['risk_color']}'>{report['assessment']['risk_emoji']} {report['assessment']['risk_level']}</div><div style='color:#7f8c8d;font-size:14px'>Risk Level</div></div><div style='text-align:center'><div style='font-size:24px;font-weight:bold;color:#3498db'>{report['assessment']['stability_score']}</div><div style='color:#7f8c8d;font-size:14px'>Stability Score</div></div><div style='text-align:center'><div style='font-size:24px;font-weight:bold;color:#27ae60'>{report['assessment']['confidence']}</div><div style='color:#7f8c8d;font-size:14px'>Confidence</div></div></div><div style='background:{report['assessment']['risk_color']};color:white;padding:10px;border-radius:5px;text-align:center;font-weight:bold'>{report['assessment']['urgency']}</div></div><div style='margin-bottom:30px'><h3 style='color:#2c3e50;border-bottom:2px solid #e74c3c;padding-bottom:5px'>Identified Issues</h3>"
    
    # Add issues
    for issue in report["issues"]:
        severity_color = {"High": "#e74c3c", "Moderate": "#f39c12", "Low": "#f39c12"}[issue["severity"]]
        html += f"<div style='margin:15px 0;padding:15px;border-left:4px solid {severity_color};background:#fdf2f2'><div style='font-weight:bold;color:#2c3e50;margin-bottom:5px'>{issue['title']} (Severity: {issue['severity']})</div><div style='color:#7f8c8d;margin-bottom:5px'>Current Value: {issue['value']}</div><div style='color:#2c3e50'>{issue['description']}</div></div>"
    
    # Add suggestions section
    html += "</div><div style='margin-bottom:30px'><h3 style='color:#2c3e50;border-bottom:2px solid #27ae60;padding-bottom:5px'>Recommendations</h3>"
    
    # Add suggestions
    for suggestion in report["suggestions"]:
        priority_color = {"HIGH": "#e74c3c", "MODERATE": "#f39c12", "LOW": "#27ae60"}[suggestion["priority"]]
        html += f"<div style='margin:15px 0;padding:15px;border-left:4px solid {priority_color};background:#f0f8f0'><div style='font-weight:bold;color:#2c3e50;margin-bottom:5px'>{suggestion['action']} (Priority: {suggestion['priority']})</div><div style='color:#7f8c8d;font-size:12px;margin-bottom:5px'>Category: {suggestion['category']}</div><div style='color:#2c3e50'>{suggestion['detail']}</div></div>"
    
    # Add footer
    html += f"</div><div style='margin-top:40px;padding-top:20px;border-top:1px solid #ddd;text-align:center'><p style='color:#95a5a6;font-size:12px;margin:5px 0'><strong>Disclaimer:</strong> {report['footer']['disclaimer']}</p><p style='color:#95a5a6;font-size:12px;margin:5px 0'><strong>Next Assessment:</strong> {report['footer']['next_assessment']}</p><p style='color:#95a5a6;font-size:12px;margin:5px 0'><strong>Generated by:</strong> {report['header']['generated_by']}</p></div></div>"
    
    return html


# ── Future Prediction ───────────────────────────────────────────────────────────
def predict_burnout_trend(clf, le, current_input: dict, days: int = 7):
    """
    Simulate burnout trend for the next N days.
    
    Args:
        clf: Trained Random Forest model
        le: Label encoder
        current_input: Current feature values dict
        days: Number of days to forecast (default: 7)
    
    Returns:
        List of dictionaries with daily predictions
    """
    import random
    
    trend_data = []
    current_state = current_input.copy()
    
    for day in range(1, days + 1):
        # Simulate realistic daily variations
        daily_variation = {
            "sleep_hours": current_state["sleep_hours"] + random.uniform(-1.5, 1.5),
            "stress_level": current_state["stress_level"] + random.uniform(-2, 2),
            "screen_time": current_state["screen_time"] + random.uniform(-2, 2),
            "study_hours": current_state["study_hours"] + random.uniform(-1, 1),
            "anxiety_level": current_state["anxiety_level"] + random.uniform(-2, 2)
        }
        
        # Apply realistic constraints
        daily_variation["sleep_hours"] = max(3.0, min(12.0, daily_variation["sleep_hours"]))
        daily_variation["stress_level"] = max(1, min(10, daily_variation["stress_level"]))
        daily_variation["screen_time"] = max(0.0, min(16.0, daily_variation["screen_time"]))
        daily_variation["study_hours"] = max(0.0, min(16.0, daily_variation["study_hours"]))
        daily_variation["anxiety_level"] = max(1, min(10, daily_variation["anxiety_level"]))
        
        # Predict for this day
        label, proba_dict, stability_score = predict_burnout(clf, le, daily_variation)
        
        trend_data.append({
            "day": day,
            "label": label,
            "probabilities": proba_dict,
            "stability_score": stability_score,
            "features": daily_variation.copy()
        })
        
        # Update current state with slight progression based on today's prediction
        # If high risk, stress and anxiety tend to increase over time
        if label == "HIGH":
            current_state["stress_level"] += 0.3
            current_state["anxiety_level"] += 0.2
            current_state["sleep_hours"] -= 0.1
        elif label == "MEDIUM":
            current_state["stress_level"] += 0.1
            current_state["anxiety_level"] += 0.1
        else:  # LOW risk
            current_state["stress_level"] -= 0.1
            current_state["anxiety_level"] -= 0.1
            current_state["sleep_hours"] += 0.1
    
    return trend_data


# ── Prediction ────────────────────────────────────────────────────────────────
def predict_burnout(clf, le, input_dict: dict):
    """
    Predict burnout risk for a single sample.
    input_dict keys must match FEATURES.
    Returns: label (str), probabilities dict {class_name: prob}, stability_score (int)
    """
    # Ensure correct feature order
    input_df = pd.DataFrame([input_dict], columns=FEATURES)
    pred_encoded   = clf.predict(input_df)[0]
    pred_proba     = clf.predict_proba(input_df)[0]

    label = le.inverse_transform([pred_encoded])[0]

    # Build probability dict aligned to class order
    proba_dict = {
        le.inverse_transform([i])[0]: round(float(p) * 100, 2)
        for i, p in enumerate(pred_proba)
    }
    
    # Calculate cognitive stability score
    stability_score = calculate_cognitive_stability_score(proba_dict)
    
    return label, proba_dict, stability_score
