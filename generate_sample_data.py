"""
generate_sample_data.py
------------------------
IMPORTANT: This creates a FAKE/SYNTHETIC dataset just so you can test that
your code runs correctly before you download the REAL dataset.

For your actual final project submission, you MUST replace data/diabetes.csv
with the real "Pima Indians Diabetes Dataset" downloaded from Kaggle:
https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

Run this once with: python generate_sample_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 600  # sample size (real dataset has 768 rows)

pregnancies = np.random.randint(0, 15, n)
glucose = np.random.normal(120, 30, n).clip(50, 200)
blood_pressure = np.random.normal(70, 12, n).clip(40, 120)
skin_thickness = np.random.normal(20, 10, n).clip(0, 60)
insulin = np.random.normal(80, 60, n).clip(0, 300)
bmi = np.random.normal(32, 7, n).clip(15, 60)
dpf = np.random.uniform(0.05, 2.5, n)
age = np.random.randint(21, 80, n)

# Create an outcome that is logically related to the inputs
# (so the model actually has something meaningful to learn)
risk_score = (
    0.03 * glucose +
    0.02 * bmi +
    0.01 * age +
    0.5 * dpf +
    np.random.normal(0, 2, n)
)
outcome = (risk_score > np.percentile(risk_score, 65)).astype(int)

df = pd.DataFrame({
    "Pregnancies": pregnancies,
    "Glucose": glucose.round(1),
    "BloodPressure": blood_pressure.round(1),
    "SkinThickness": skin_thickness.round(1),
    "Insulin": insulin.round(1),
    "BMI": bmi.round(1),
    "DiabetesPedigreeFunction": dpf.round(3),
    "Age": age,
    "Outcome": outcome
})

df.to_csv("data/diabetes.csv", index=False)
print(f"Sample data created: data/diabetes.csv ({len(df)} rows)")
print("Remember to replace this with the REAL Kaggle dataset before final submission!")
