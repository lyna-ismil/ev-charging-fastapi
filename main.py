import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from config import DIR_MODELS, FEATURE_NAMES

# Initialize the FastAPI app
app = FastAPI()

# Load the trained model
# Make sure to use the correct path based on your config.py settings
model = joblib.load(f"{DIR_MODELS}/HistGradientBoostingRegressor.joblib")

# Define the input data model using Pydantic
class PredictionInput(BaseModel):
    weekday: int
    weekend: int
    holiday: int
    month: int
    StartCos: float
    StartSin: float
    StartHourNorm: float
    TimeSinceLastStop: float
    sessionsToday: int
    LastDuration: float
    LastConsumedkWh: float
    CarKW: float
    CarKWh: float

# Define the prediction endpoint
@app.post("/predict")
def predict(input_data: PredictionInput):
    """
    Takes in charging session features and predicts the charging duration.
    """
    # Convert the input data to a pandas DataFrame
    input_df = pd.DataFrame([input_data.dict()])

    # Ensure the columns are in the same order as during training
    input_df = input_df[FEATURE_NAMES]

    # Make a prediction
    prediction = model.predict(input_df)

    # Return the prediction
    return {"predicted_duration": prediction[0]}

# Optional: Add a root endpoint for health checks
@app.get("/")
def read_root():
    return {"status": "online"}