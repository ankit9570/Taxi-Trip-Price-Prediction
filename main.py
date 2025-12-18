from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# --------------------------------------------------
# Load artifacts
# --------------------------------------------------
model = joblib.load("model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
use_scaler = joblib.load("use_scaler.pkl")

scaler = None
if use_scaler:
    scaler = joblib.load("scaler.pkl")

# --------------------------------------------------
# Create FastAPI app
# --------------------------------------------------
app = FastAPI(
    title="Taxi Trip Price Prediction API",
    description="ML API with automatic scaler handling",
    version="2.0.0"
)

# --------------------------------------------------
# Input schema
# --------------------------------------------------
class TripInput(BaseModel):
    Trip_Distance_km: float
    Passenger_Count: float
    Base_Fare: float
    Per_Km_Rate: float
    Per_Minute_Rate: float
    Trip_Duration_Minutes: float
    Time_of_Day_Evening: int
    Time_of_Day_Morning: int
    Time_of_Day_Night: int
    Day_of_Week_Weekend: int
    Traffic_Conditions_Low: int
    Traffic_Conditions_Medium: int
    Weather_Rain: int
    Weather_Snow: int

# --------------------------------------------------
# Health check
# --------------------------------------------------
@app.get("/")
def home():
    return {
        "status": "running",
        "model_type": type(model).__name__,
        "use_scaler": use_scaler
    }

# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------
@app.post("/predict")
def predict_price(data: TripInput):

    # Convert input to DataFrame
    input_dict = data.dict()
    input_df = pd.DataFrame([input_dict])

    # Ensure correct column order
    input_df = input_df[feature_columns]

    # Apply scaler ONLY if required
    if scaler is not None:
        input_df = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_df)[0]

    return {
        "Predicted_Trip_Price": round(float(prediction), 2)
    }
