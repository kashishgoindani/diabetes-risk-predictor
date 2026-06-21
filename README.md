<<<<<<< HEAD
# Diabetes Risk Predictor - Setup Guide (Step by Step)

Follow these steps in order. Don't skip any step.

## STEP 1: Install VS Code Extensions
1. Open VS Code
2. Click the Extensions icon on the left sidebar (looks like 4 squares)
3. Search "Python" -> install the one by Microsoft (it auto-installs Pylance too)
4. (Optional) Search "Jupyter" -> install it too, useful for data exploration

## STEP 2: Open This Project Folder in VS Code
1. File -> Open Folder
2. Select the "diabetes-predictor" folder (this one)

## STEP 3: Open the Terminal Inside VS Code
- Menu: Terminal -> New Terminal
(A terminal panel opens at the bottom)

## STEP 4: Create a Virtual Environment (recommended, not compulsory)
Run this in the terminal:
```
python -m venv venv
```
Then activate it:
- Windows:  `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

You'll see `(venv)` appear at the start of your terminal line - that means it worked.

## STEP 5: Install Required Libraries
Run this in the terminal:
```
pip install -r requirements.txt
```
Wait for it to finish (might take 1-2 minutes).

## STEP 6: Get the Real Dataset (IMPORTANT)
Right now, `data/diabetes.csv` has FAKE sample data (just so you can test the code works).
For your real project, you must replace it with the actual dataset:

1. Go to: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
2. Download the CSV (you may need a free Kaggle account)
3. Rename the downloaded file to `diabetes.csv`
4. Put it inside the `data` folder, replacing the fake one

(If you'd rather test everything first with fake data, you can skip this step for now
and come back to it later - the fake data has the same column names so everything will
still work, you'll just swap the file later.)

## STEP 7: Train the Models
In the terminal, run:
```
python train_model.py
```
This trains Logistic Regression and Random Forest, and saves them in a new `models/` folder.
You should see accuracy/precision/recall numbers printed in the terminal.

## STEP 8: Run the Web App
In the terminal, run:
```
streamlit run app.py
```
A browser tab will open automatically (usually at http://localhost:8501).
You'll see two pages in the sidebar:
- **Predict**: enter health data, get a prediction
- **Model Comparison Dashboard**: see accuracy/precision/recall/F1/confusion matrix for both models

## STEP 9: Whenever You Change the Dataset or Code
- If you change `data/diabetes.csv` -> rerun `python train_model.py`
- If you change `app.py` -> just save the file, Streamlit auto-refreshes the browser

---

## What's Left For You To Do (for full 40 marks)
This starter project covers the technical mandatory requirements. You still need to:

1. **Data Preprocessing & Feature Engineering** - look at the dataset, check for
   missing/invalid values, maybe add new features (e.g. BMI category, age groups).
   Add this logic into `train_model.py`.
2. **Try a 3rd algorithm** (optional but strengthens your comparison) - e.g. add
   K-Nearest Neighbors using the same pattern as Logistic Regression/Random Forest
   in `train_model.py`.
3. **Write the Project Report (8-15 pages)** covering:
   Problem Statement, Literature Review, Dataset Description, Data Preprocessing,
   Feature Engineering, Algorithms Used, Model Training, Evaluation Results,
   Comparison Analysis, Conclusion and Future Work.
4. **Practice your Live Demo** - showing user input -> prediction -> dashboard.

## File Structure
```
diabetes-predictor/
  data/
    diabetes.csv          <- your dataset goes here
  models/                  <- auto-created after training (don't make this manually)
  train_model.py           <- trains and evaluates the models
  app.py                   <- the Streamlit web app
  generate_sample_data.py  <- only for creating fake test data
  requirements.txt         <- list of libraries needed
  README.md                <- this file
```
=======
# diabetes-risk-predictor
ML-based diabetes risk prediction app using Logistic Regression &amp; Random Forest, built with Streamlit. Includes EDA, feature engineering, and model comparison dashboard.
>>>>>>> 26bdc4f094fce5494b2b7ad085f401a0e71414f3
