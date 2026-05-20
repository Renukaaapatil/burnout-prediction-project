"""
recommendations.py
Human Cognitive System for Burnout Prediction
Rule-based recommendation engine based on user input values.
"""


def get_recommendations(
    sleep_hours: float,
    stress_level: float,
    screen_time: float,
    study_hours: float,
    anxiety_level: float,
    burnout_label: str
) -> list[dict]:
    """
    Returns a list of recommendation dicts:
        {"icon": "...", "title": "...", "detail": "..."}

    Rules:
        sleep_hours  < 6  → Increase sleep
        stress_level > 7  → Reduce stress
        screen_time  > 8  → Limit screen usage
        anxiety_level> 7  → Practice relaxation techniques
        burnout == High   → Seek professional support
    """
    recs = []

    # Rule 1 – Sleep
    if sleep_hours < 6:
        recs.append({
            "icon": "🌙",
            "title": "Increase Sleep Duration",
            "detail": (
                f"You are sleeping only {sleep_hours:.1f} hours. "
                "Adults need 7–9 hours of quality sleep. "
                "Establish a consistent bedtime routine and avoid screens 1 hour before bed."
            )
        })

    # Rule 2 – Stress
    if stress_level > 7:
        recs.append({
            "icon": "🧘",
            "title": "Reduce Stress Levels",
            "detail": (
                f"Your stress level is {stress_level:.0f}/10, which is quite high. "
                "Try time-blocking your tasks, take regular breaks (Pomodoro technique), "
                "and talk to someone you trust about your workload."
            )
        })

    # Rule 3 – Screen Time
    if screen_time > 8:
        recs.append({
            "icon": "📵",
            "title": "Limit Screen Usage",
            "detail": (
                f"You are spending {screen_time:.1f} hours on screens. "
                "Excessive screen time strains eyes and disrupts sleep. "
                "Use the 20-20-20 rule: every 20 minutes, look 20 feet away for 20 seconds."
            )
        })

    # Rule 4 – Anxiety
    if anxiety_level > 7:
        recs.append({
            "icon": "💆",
            "title": "Practice Relaxation Techniques",
            "detail": (
                f"Your anxiety level is {anxiety_level:.0f}/10. "
                "Consider deep-breathing exercises (4-7-8 technique), mindfulness meditation, "
                "or journaling to help calm your mind."
            )
        })

    # Rule 5 – High Burnout Override
    if burnout_label.upper() == "HIGH":
        recs.append({
            "icon": "🏥",
            "title": "Seek Professional Support",
            "detail": (
                "Your overall burnout risk is HIGH. "
                "Please consult a mental health professional or counselor. "
                "Burnout at this level can have serious long-term health consequences."
            )
        })

    # If everything is within healthy range
    if not recs:
        recs.append({
            "icon": "✅",
            "title": "You're Doing Well!",
            "detail": (
                "All your indicators are within healthy ranges. "
                "Keep maintaining good sleep habits, balanced screen time, "
                "and your current stress management practices."
            )
        })

    return recs
