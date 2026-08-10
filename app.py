from fastapi import FastAPI, Body
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("fraud_model.pkl")


@app.get("/")
def home():
    return {"message": "Credit Card Fraud Detection API is running"}


@app.post("/predict")
def predict(features: list[float] = Body(...)):

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)[0]

    if prediction == 1:
        result = "Fraud"
    else:
        result = "Normal"

    return {
        "prediction": int(prediction),
        "result": result
    }