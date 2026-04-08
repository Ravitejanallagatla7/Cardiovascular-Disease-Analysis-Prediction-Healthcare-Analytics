"""
Cardiovascular Disease Analysis & Prediction
=============================================
Author : Raviteja Nallagatla
Dataset: 1,025 patient records with 13 clinical features
Tools  : Python (Pandas, Matplotlib, Seaborn, Scikit-learn), Logistic Regression
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE_POS = "#E24B4A"
PALETTE_NEG = "#185FA5"

# ── 1. Load Data ─────────────────────────────────────────────────────────────
print("=" * 60)
print("CARDIOVASCULAR DISEASE ANALYSIS & PREDICTION")
print("=" * 60)

df = pd.read_csv("heart_disease_data.csv")
print(f"\n[INFO] Dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# Feature descriptions for readability
feature_desc = {
    "age": "Age (years)",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type (0-3)",
    "trestbps": "Resting Blood Pressure (mmHg)",
    "chol": "Serum Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar >120mg/dl (1=True)",
    "restecg": "Resting ECG Results (0-2)",
    "thalach": "Max Heart Rate Achieved (bpm)",
    "exang": "Exercise-Induced Angina (1=Yes)",
    "oldpeak": "ST Depression (exercise vs rest)",
    "slope": "Slope of Peak Exercise ST Segment",
    "ca": "No. of Major Vessels (0-3)",
    "thal": "Thalassemia (1=Normal, 2=Fixed, 3=Reversible)",
}

# ── 2. EDA ───────────────────────────────────────────────────────────────────
print("\n[EDA] Basic statistics")
print(df.describe().round(2).to_string())

disease = df[df["target"] == 1]
healthy = df[df["target"] == 0]
print(f"\n  Disease positive : {len(disease)} ({len(disease)/len(df)*100:.1f}%)")
print(f"  Healthy          : {len(healthy)} ({len(healthy)/len(df)*100:.1f}%)")
print(f"  Avg age (disease): {disease['age'].mean():.1f}")
print(f"  Avg age (healthy): {healthy['age'].mean():.1f}")
print(f"  Male disease rate: {disease['sex'].mean()*100:.1f}%")

# ── 3. Visualisations ────────────────────────────────────────────────────────
print("\n[INFO] Generating EDA charts...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Cardiovascular Disease — Exploratory Data Analysis", fontsize=15, fontweight="bold")

# 3a. Target distribution
ax = axes[0, 0]
counts = df["target"].value_counts()
ax.bar(["Healthy", "Disease"], counts.values,
       color=[PALETTE_NEG, PALETTE_POS], edgecolor="none", width=0.5)
ax.set_title("Disease vs Healthy", fontweight="bold")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + 5, f"{v} ({v/len(df)*100:.0f}%)", ha="center", fontsize=9)

# 3b. Age distribution
ax = axes[0, 1]
ax.hist(healthy["age"], bins=15, alpha=0.7, color=PALETTE_NEG, label="Healthy", edgecolor="white")
ax.hist(disease["age"], bins=15, alpha=0.7, color=PALETTE_POS, label="Disease", edgecolor="white")
ax.set_title("Age Distribution by Outcome", fontweight="bold")
ax.set_xlabel("Age")
ax.set_ylabel("Count")
ax.legend()

# 3c. Max heart rate vs age (scatter)
ax = axes[0, 2]
ax.scatter(healthy["age"], healthy["thalach"], alpha=0.4, color=PALETTE_NEG, s=20, label="Healthy")
ax.scatter(disease["age"], disease["thalach"], alpha=0.4, color=PALETTE_POS, s=20, label="Disease")
ax.set_title("Max Heart Rate vs Age", fontweight="bold")
ax.set_xlabel("Age")
ax.set_ylabel("Max Heart Rate (bpm)")
ax.legend()

# 3d. Chest pain type
ax = axes[1, 0]
cp_labels = ["Typical Angina", "Atypical Angina", "Non-anginal", "Asymptomatic"]
cp_disease = disease["cp"].value_counts().reindex([0,1,2,3], fill_value=0)
cp_healthy = healthy["cp"].value_counts().reindex([0,1,2,3], fill_value=0)
x = np.arange(4)
ax.bar(x - 0.2, cp_healthy.values, 0.4, label="Healthy", color=PALETTE_NEG, edgecolor="none")
ax.bar(x + 0.2, cp_disease.values, 0.4, label="Disease", color=PALETTE_POS, edgecolor="none")
ax.set_xticks(x)
ax.set_xticklabels(cp_labels, rotation=15, fontsize=8)
ax.set_title("Chest Pain Type by Outcome", fontweight="bold")
ax.legend()

# 3e. Correlation heatmap
ax = axes[1, 1]
corr = df.corr()["target"].drop("target").sort_values()
colors = [PALETTE_POS if v > 0 else PALETTE_NEG for v in corr.values]
ax.barh(corr.index, corr.values, color=colors, edgecolor="none")
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_title("Feature Correlation with Target", fontweight="bold")
ax.set_xlabel("Pearson Correlation")

# 3f. Cholesterol distribution
ax = axes[1, 2]
ax.hist(healthy["chol"], bins=20, alpha=0.7, color=PALETTE_NEG, label="Healthy", edgecolor="white")
ax.hist(disease["chol"], bins=20, alpha=0.7, color=PALETTE_POS, label="Disease", edgecolor="white")
ax.set_title("Cholesterol Distribution by Outcome", fontweight="bold")
ax.set_xlabel("Cholesterol (mg/dl)")
ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/eda_charts.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR}/eda_charts.png")

# ── 4. Feature Engineering ───────────────────────────────────────────────────
df["age_group"] = pd.cut(df["age"], bins=[0,40,55,70,100],
                          labels=["<40","40-55","55-70","70+"])
df["high_chol"] = (df["chol"] > 240).astype(int)
df["high_bp"] = (df["trestbps"] > 140).astype(int)
df["low_thalach"] = (df["thalach"] < 120).astype(int)

# ── 5. Model Training ─────────────────────────────────────────────────────────
print("\n[MODEL] Training Logistic Regression...")

features = ["age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
X = df[features]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression pipeline
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
y_pred = lr_pipeline.predict(X_test)
y_prob = lr_pipeline.predict_proba(X_test)[:, 1]

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(lr_pipeline, X, y, cv=cv, scoring="accuracy")

print(f"\n  Accuracy  : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"  Precision : {precision_score(y_test, y_pred)*100:.2f}%")
print(f"  Recall    : {recall_score(y_test, y_pred)*100:.2f}%")
print(f"  F1 Score  : {f1_score(y_test, y_pred)*100:.2f}%")
print(f"  CV Accuracy (5-fold): {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

print("\n[Classification Report]\n")
print(classification_report(y_test, y_pred, target_names=["Healthy", "Disease"]))

# ── 6. Model Visualisations ──────────────────────────────────────────────────
print("[INFO] Generating model evaluation charts...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Logistic Regression — Model Evaluation", fontsize=14, fontweight="bold")

# Confusion matrix
ax = axes[0]
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Healthy", "Disease"],
            yticklabels=["Healthy", "Disease"],
            linewidths=0.5)
ax.set_title("Confusion Matrix", fontweight="bold")
ax.set_ylabel("Actual")
ax.set_xlabel("Predicted")

# ROC curve
ax = axes[1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
ax.plot(fpr, tpr, color=PALETTE_POS, lw=2, label=f"AUC = {roc_auc:.3f}")
ax.plot([0,1],[0,1], color="gray", linestyle="--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve", fontweight="bold")
ax.legend(loc="lower right")

# Feature importance (logistic regression coefficients)
ax = axes[2]
coefs = lr_pipeline.named_steps["model"].coef_[0]
feat_imp = pd.Series(coefs, index=features).sort_values()
colors = [PALETTE_POS if v > 0 else PALETTE_NEG for v in feat_imp.values]
ax.barh(feat_imp.index, feat_imp.values, color=colors, edgecolor="none")
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_title("Feature Coefficients", fontweight="bold")
ax.set_xlabel("Coefficient Value")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {OUTPUT_DIR}/model_evaluation.png")

# ── 7. Export predictions for Tableau ───────────────────────────────────────
df_out = df.copy()
df_out["predicted_disease"] = lr_pipeline.predict(X)
df_out["disease_probability"] = lr_pipeline.predict_proba(X)[:, 1].round(3)
df_out["risk_level"] = pd.cut(
    df_out["disease_probability"],
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)
df_out.to_csv(f"{OUTPUT_DIR}/predictions_for_tableau.csv", index=False)
print(f"  Saved: {OUTPUT_DIR}/predictions_for_tableau.csv")
print("\n[DONE] Import predictions_for_tableau.csv into Tableau to build risk dashboard.")
