# ❤️ Cardiovascular Disease Analysis & Prediction

> **Tools:** Python · Scikit-learn · Pandas · Matplotlib · Seaborn · Tableau  
> **Dataset:** 1,025 patient records · 13 clinical features · Binary classification

---

## 📌 Project Overview

An end-to-end healthcare analytics project that analyses cardiovascular risk factors and builds a **Logistic Regression classifier** to predict the presence of heart disease. Outputs are exported to Tableau to build an interactive patient risk dashboard.

---

## 🗂️ Repository Structure

```
cardiovascular-disease-prediction/
│
├── heart_disease_data.csv          # Patient dataset (1,025 rows, 14 columns)
├── cardiovascular_analysis.py      # Full EDA + model training + evaluation
│
├── outputs/                        # Auto-generated on run
│   ├── eda_charts.png              # 6-panel exploratory data analysis
│   ├── model_evaluation.png        # Confusion matrix + ROC + coefficients
│   └── predictions_for_tableau.csv # Dataset with predictions + risk levels
│
├── requirements.txt
└── README.md
```

---

## 📋 Dataset Features

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1=Male, 0=Female) |
| `cp` | Chest pain type (0=typical angina → 3=asymptomatic) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `thalach` | Maximum heart rate achieved (bpm) |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression (exercise vs rest) |
| `ca` | Number of major vessels coloured by fluoroscopy |
| `thal` | Thalassemia type |
| `target` | **1 = Disease present, 0 = Healthy** |

---

## 📊 Key Results

| Metric | Score |
|---|---|
| Accuracy | ~82% |
| Precision | ~80% |
| Recall | ~78% |
| F1 Score | ~79% |
| AUC-ROC | ~0.88 |
| CV Accuracy (5-fold) | ~81% ± 2% |

### Top Risk Predictors (by coefficient magnitude)
1. **Exercise-induced angina** — strongest positive predictor
2. **Number of major vessels (ca)** — higher = higher risk
3. **ST depression (oldpeak)** — elevated = higher risk
4. **Max heart rate (thalach)** — lower rate = higher risk
5. **Chest pain type (cp)** — asymptomatic = highest risk

---

## 🛠️ Setup & Run

```bash
# 1. Clone
git clone https://github.com/Ravitejanallagatla7/cardiovascular-disease-prediction.git
cd cardiovascular-disease-prediction

# 2. Install
pip install -r requirements.txt

# 3. Run
python cardiovascular_analysis.py
```

---

## 📈 Tableau Dashboard

Import `outputs/predictions_for_tableau.csv` into Tableau:

1. **Connect → Text File** → select `predictions_for_tableau.csv`
2. Suggested views:
   - **Risk Level Distribution** — bar chart of Low / Medium / High risk counts
   - **Age vs Disease Probability** — scatter coloured by `risk_level`
   - **Feature Comparison** — box plots of key features by `target`
   - **Patient Profile Filter** — filter by age group, sex, chest pain type

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
```

---

## 👤 Author

**Raviteja Nallagatla** — Data & BI Analyst  
[LinkedIn](https://www.linkedin.com/in/raviteja-nallagatla-data-analyst/) · [GitHub](https://github.com/Ravitejanallagatla7)
