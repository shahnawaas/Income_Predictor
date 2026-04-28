# main.py

from fastapi import FastAPI
from pydantic import BaseModel
from model import predict_income, train_model
import pandas as pd

app = FastAPI()

class IncomeInput(BaseModel):
    age: int
    education_years: int

@app.post("/predict/")
def get_income_prediction(data: IncomeInput):
    result = predict_income(data.age, data.education_years)
    return {"predicted_income": result}

class NewDataInput(BaseModel):
    age: int
    education_years: int
    income: float

@app.post("/add-data/")
def add_new_data(entry: NewDataInput):
    # Append to CSV
    df = pd.read_csv("data.csv")
    new_row = {
        "age": entry.age,
        "education_years": entry.education_years,
        "income": entry.income
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv("data.csv", index=False)

    # Retrain the model automatically
    train_model()

    return {"message": "Data added and model retrained!"}
