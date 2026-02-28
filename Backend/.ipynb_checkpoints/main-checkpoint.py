from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np

# Create FastAPI app
app = FastAPI(title="Cardio Risk Prediction API")

# Load trained classifier and scaler
model = joblib.load("model.pkl")    # XGBClassifier
scaler = joblib.load("scaler.pkl")  # Scaler used during training

# Define input schema
class InputData(BaseModel):
    age: int
    gender: int
    height: int
    weight: int
    ap_hi: int
    ap_lo: int
    cholesterol: int
    gluc: int
    smoke: int
    alco: int
    active: int

@app.post("/predict")
def predict(data: InputData):
    try:
        # 1️⃣ Calculate BMI
        height_m = data.height / 100
        bmi = data.weight / (height_m ** 2)

        # 2️⃣ Prepare input DataFrame
        input_data = pd.DataFrame([{
            "age": data.age,
            "gender": data.gender,
            "height": data.height,
            "weight": data.weight,
            "ap_hi": data.ap_hi,
            "ap_lo": data.ap_lo,
            "cholesterol": data.cholesterol,
            "gluc": data.gluc,
            "smoke": data.smoke,
            "alco": data.alco,
            "active": data.active,
            "bmi": bmi
        }])

        # 3️⃣ Scale input
        input_scaled = scaler.transform(input_data)

        # 4️⃣ Predict probability (class 1 = high risk)
        probability = model.predict_proba(input_scaled)[0][1]

        # 5️⃣ Map probability to risk category
        if probability < 0.4:
            risk = "Low Risk"
        elif probability < 0.7:
            risk = "Moderate Risk"
        else:
            risk = "High Risk"

        return {
            "risk_probability": round(float(probability), 2),
            "risk": risk
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
