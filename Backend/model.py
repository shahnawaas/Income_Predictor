# model.py

import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

MODEL_PATH = "income_model.pkl"

# Load data and train model
def train_model():
    data = pd.read_csv("data.csv")
    X = data[["age", "education_years"]]
    y = data["income"]
    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

# Predict income
def predict_income(age: int, education_years: int):
    if not os.path.exists(MODEL_PATH):
        train_model()

    model = joblib.load(MODEL_PATH)
    X = [[age, education_years]]
    prediction = model.predict(X)[0]
    return round(prediction, 2)
