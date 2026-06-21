"""
train_model.py
----------------
Loads data/diabetes.csv, trains TWO ML models (Logistic Regression + Random Forest),
evaluates both, and saves everything the Streamlit app needs:
  - models/logistic_regression.pkl
  - models/random_forest.pkl
  - models/scaler.pkl
  - models/metrics.json   (accuracy, precision, recall, f1, confusion matrix, training time)

Run this with: python train_model.py
"""

import time
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)
import os

os.makedirs("models", exist_ok=True)

# 1. Load data
df = pd.read_csv("data/diabetes.csv")
print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Basic cleaning: replace impossible zero values in some medical columns with column median
zero_invalid_cols = ["Glucose", "BloodPressure", "BMI"]
for col in zero_invalid_cols:
    if col in df.columns:
        df[col] = df[col].replace(0, df[col].median())

# 3. Split features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}
models = {}

# 5. Train Logistic Regression
start = time.time()
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_scaled, y_train)
train_time_lr = time.time() - start
pred_lr = log_reg.predict(X_test_scaled)
proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

results["Logistic Regression"] = {
    "accuracy": round(accuracy_score(y_test, pred_lr), 4),
    "precision": round(precision_score(y_test, pred_lr), 4),
    "recall": round(recall_score(y_test, pred_lr), 4),
    "f1_score": round(f1_score(y_test, pred_lr), 4),
    "roc_auc": round(roc_auc_score(y_test, proba_lr), 4),
    "training_time_sec": round(train_time_lr, 4),
    "confusion_matrix": confusion_matrix(y_test, pred_lr).tolist()
}
models["Logistic Regression"] = log_reg

# 6. Train Random Forest
start = time.time()
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_scaled, y_train)
train_time_rf = time.time() - start
pred_rf = rf.predict(X_test_scaled)
proba_rf = rf.predict_proba(X_test_scaled)[:, 1]

results["Random Forest"] = {
    "accuracy": round(accuracy_score(y_test, pred_rf), 4),
    "precision": round(precision_score(y_test, pred_rf), 4),
    "recall": round(recall_score(y_test, pred_rf), 4),
    "f1_score": round(f1_score(y_test, pred_rf), 4),
    "roc_auc": round(roc_auc_score(y_test, proba_rf), 4),
    "training_time_sec": round(train_time_rf, 4),
    "confusion_matrix": confusion_matrix(y_test, pred_rf).tolist()
}
models["Random Forest"] = rf

# 7. Save everything
joblib.dump(log_reg, "models/logistic_regression.pkl")
joblib.dump(rf, "models/random_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(feature_names, "models/feature_names.pkl")

with open("models/metrics.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nTraining complete. Results:")
for model_name, metrics in results.items():
    print(f"\n{model_name}:")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v}")

print("\nSaved models and metrics to the 'models/' folder.")
print("Now run: streamlit run app.py")
