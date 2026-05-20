"""
generate_dataset.py
Generates a synthetic burnout dataset for testing the system.
Run once to create: python generate_dataset.py
Output: burnout_dataset.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 500

sleep_hours   = np.random.uniform(3, 10, n)
stress_level  = np.random.randint(1, 11, n)
screen_time   = np.random.uniform(1, 14, n)
study_hours   = np.random.uniform(1, 14, n)
anxiety_level = np.random.randint(1, 11, n)

# Rule-based label assignment (realistic logic)
burnout_risk = []
for i in range(n):
    score = 0
    if sleep_hours[i]   < 5:   score += 2
    elif sleep_hours[i] < 6.5: score += 1
    if stress_level[i]  > 7:   score += 2
    elif stress_level[i]> 5:   score += 1
    if screen_time[i]   > 9:   score += 2
    elif screen_time[i] > 6:   score += 1
    if anxiety_level[i] > 7:   score += 2
    elif anxiety_level[i]> 5:  score += 1
    if study_hours[i]   > 10:  score += 1

    if score >= 6:
        burnout_risk.append("High")
    elif score >= 3:
        burnout_risk.append("Medium")
    else:
        burnout_risk.append("Low")

df = pd.DataFrame({
    "sleep_hours":   np.round(sleep_hours, 1),
    "stress_level":  stress_level,
    "screen_time":   np.round(screen_time, 1),
    "study_hours":   np.round(study_hours, 1),
    "anxiety_level": anxiety_level,
    "burnout_risk":  burnout_risk,
})

df.to_csv("burnout_dataset.csv", index=False)
print(f"Dataset saved: burnout_dataset.csv ({len(df)} rows)")
print(df["burnout_risk"].value_counts())
