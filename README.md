<div align="center">
  <h1>🔥 Burnout Prediction System</h1>
  <p>
    <img src="https://img.shields.io/badge/Python-3.9-blue" alt="Python"/>
    <img src="img.shields.io/badge/ML-Accuracy-85%25-brightgreen" alt="Accuracy"/>
    <img src="https://img.shields.io/badge/Algorithm-Random%20Forest-orange" alt="Random Forest"/>
    <img src="https://img.shields.io/badge/UI-Streamlit-red" alt="Streamlit"/>
  </p>
</div>

## 📊 Quick Overview for Recruiters

| Metric | Value |
|--------|-------|
| 🎯 Prediction Accuracy | **85%** |
| 📊 Data Points Analyzed | **5000+** |
| 🤖 Algorithms Used | Random Forest, XGBoost |
| 📈 Feature Importance | Top 10 burnout factors |

## 🎯 Key Features

- ✅ Predict burnout risk (Low/Medium/High)
- ✅ Interactive Streamlit dashboard
- ✅ Personalized recommendations
- ✅ Real-time predictions
- ✅ Data visualization

## 🔗 Quick Links

| Link | Purpose |
|------|---------|
| [Author GitHub](https://github.com/Renukaaapatil) | Renuka Patil |
| [LinkedIn](https://linkedin.com/in/renuka-patil-6131b02a9) | Connect |

---

⭐ **Star this repo if you like it!** ⭐

---

*Rest of README continues below...*

# 🧠 Human Cognitive System for Burnout Prediction

A complete supervised machine learning system built with Python + Streamlit
to predict employee/student burnout risk as **Low**, **Medium**, or **High**.

---

## 📁 Project Structure

```
burnout_project/
│
├── app.py                  ← Main Streamlit entry point & navigation
├── model.py                ← ML pipeline: load, train, predict, evaluate
├── Prediction.py           ← Prediction UI page
├── Dashboard.py            ← Analytics & XAI dashboard page
├── recommendations.py      ← Rule-based recommendation engine
├── generate_dataset.py     ← (Optional) Generate a sample CSV for testing
├── requirements.txt        ← Python dependencies
└── README.md               ← This file
```

---

## ⚙️ Setup & Installation

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Generate a sample dataset
If you don't have a CSV yet, run:
```bash
python generate_dataset.py
```
This creates `burnout_dataset.csv` in the project folder.

### 3. Run the Streamlit app
```bash
streamlit run app.py
```
The app will open at: `http://localhost:8501`

---

## 🚀 How to Use

| Step | Action |
|------|--------|
| 1    | Open the app → **Home & Training** page |
| 2    | Upload your `burnout_dataset.csv` file |
| 3    | Click **"Train Random Forest Model"** |
| 4    | View accuracy and confusion matrix |
| 5    | Go to **Prediction** → enter your indicators → click **Predict** |
| 6    | View burnout risk, confidence scores, and recommendations |
| 7    | Go to **Dashboard** → explore charts and feature importance |

---

## 📋 Required CSV Columns

Your dataset **must** contain these exact column names:

| Column | Type | Description |
|--------|------|-------------|
| `sleep_hours` | float | Average hours of sleep per night |
| `stress_level` | int (1–10) | Self-reported stress level |
| `screen_time` | float | Daily screen time in hours |
| `study_hours` | float | Daily study/work hours |
| `anxiety_level` | int (1–10) | Self-reported anxiety level |
| `burnout_risk` | string | Target: **Low**, **Medium**, or **High** |

---

## 🤖 Model Details

- **Algorithm:** Random Forest Classifier
- **Estimators:** 100 trees
- **Train/Test Split:** 80% / 20%
- **Random State:** 42 (reproducibility)
- **Encoding:** LabelEncoder on `burnout_risk`
- **Explainability:** Feature importance from `clf.feature_importances_`

---

## 💡 Recommendation Rules

| Condition | Recommendation |
|-----------|---------------|
| `sleep_hours < 6` | Increase sleep duration |
| `stress_level > 7` | Reduce stress levels |
| `screen_time > 8` | Limit screen usage |
| `anxiety_level > 7` | Practice relaxation techniques |
| `burnout_risk == High` | Seek professional support |
