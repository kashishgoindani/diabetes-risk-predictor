"""
app.py
-------
The web application. Has two pages:
  1. Predict  -> user enters their health data, gets a prediction
  2. Dashboard -> compares the two trained models (accuracy, precision, recall, F1, confusion matrix)

Run this with: streamlit run app.py
(Make sure you ran train_model.py at least once first.)
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Diabetes Risk Predictor", layout="wide")

# ---------- Load trained models & metrics ----------
@st.cache_resource
def load_artifacts():
    log_reg = joblib.load("models/logistic_regression.pkl")
    rf = joblib.load("models/random_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    return log_reg, rf, scaler, feature_names, metrics

try:
    log_reg, rf, scaler, feature_names, metrics = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Please run `python train_model.py` first, then restart this app.")
    st.stop()

st.title("Diabetes Risk Predictor")
st.caption("A Machine Learning web app for diabetes risk prediction using two trained models.")

page = st.sidebar.radio("Navigate", ["Predict", "Model Comparison Dashboard"])

# ============================================================
# PAGE 1: PREDICT
# ============================================================
if page == "Predict":
    st.header("Enter Patient Information")

    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose Level", 0, 250, 110)
        blood_pressure = st.number_input("Blood Pressure", 0, 150, 70)
        skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
    with col2:
        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 70.0, 28.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 30)

    model_choice = st.selectbox("Choose Model for Prediction", ["Logistic Regression", "Random Forest"])

    if st.button("Predict"):
        input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness,
                                     insulin, bmi, dpf, age]], columns=feature_names)
        input_scaled = scaler.transform(input_data)

        model = log_reg if model_choice == "Logistic Regression" else rf
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        st.subheader("Result")
        if prediction == 1:
            st.error(f"High Risk of Diabetes (probability: {probability:.1%})")
        else:
            st.success(f"Low Risk of Diabetes (probability: {probability:.1%})")

# ============================================================
# PAGE 2: MODEL COMPARISON DASHBOARD
# ============================================================
else:
    st.header("Model Comparison Dashboard")

    metric_rows = []
    for model_name, m in metrics.items():
        metric_rows.append({
            "Model": model_name,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1 Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "Training Time (s)": m["training_time_sec"]
        })
    metrics_df = pd.DataFrame(metric_rows)

    st.subheader("Performance Table")
    st.dataframe(metrics_df, use_container_width=True)

    st.subheader("Metric Comparison Chart")
    chart_df = metrics_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]]
    st.bar_chart(chart_df)

    st.subheader("Confusion Matrices")
    cols = st.columns(len(metrics))
    for col, (model_name, m) in zip(cols, metrics.items()):
        with col:
            st.markdown(f"**{model_name}**")
            cm = np.array(m["confusion_matrix"])
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["No Diabetes", "Diabetes"],
                        yticklabels=["No Diabetes", "Diabetes"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)
