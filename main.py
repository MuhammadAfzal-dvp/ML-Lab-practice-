from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Cloud Diabetes Prediction API")
model = joblib.load("model.pkl")

class PatientData(BaseModel):
    Pregnancies: int = 2
    Glucose: float = 120.0
    BloodPressure: float = 70.0
    SkinThickness: float = 20.0
    Insulin: float = 80.0
    BMI: float = 25.5
    DiabetesPedigreeFunction: float = 0.5
    Age: int = 30

@app.get("/")
def home():
    return {"status": "Cloud API is Live!", "test_here": "/docs"}

@app.post("/predict")
def predict(data: PatientData):
    features = np.array([[
        data.Pregnancies, data.Glucose, data.BloodPressure,
        data.SkinThickness, data.Insulin, data.BMI,
        data.DiabetesPedigreeFunction, data.Age
    ]])
    prediction = model.predict(features)[0]
    result = "Diabetic" if prediction == 1 else "Not Diabetic"
    return {"prediction": int(prediction), "result": result}
