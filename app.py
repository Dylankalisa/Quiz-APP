from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from explain import get_feature_importance

# Initialize the FastAPI app
app = FastAPI(
    title="Churn Predictor API",
    description="An API to predict user churn and provide explanations using a trained Random Forest model and SHAP.",
    version="1.0.0"
)

# Define the input data model using Pydantic
class UserData(BaseModel):
    recency: int
    frequency: int
    engagement: float

# Load the trained model
# This is done at startup to avoid loading it on every request
try:
    model = joblib.load('churn_model.joblib')
except FileNotFoundError:
    print("Error: Model file 'churn_model.joblib' not found.")
    print("Please run train.py to generate the model file before starting the API.")
    # In a real application, you might want to handle this more gracefully
    # For this example, we'll let it raise an error if the file is missing.
    model = None

# Define the prediction endpoint
@app.post("/predict")
async def predict_churn(user_data: UserData):
    """
    Predicts the churn probability for a single user and provides feature explanations.

    - **recency**: Days since the user's last activity.
    - **frequency**: Number of user activities in a given period.
    - **engagement**: A metric representing user interaction (e.g., time spent, features used).

    Returns a JSON object with the churn probability and a dictionary of
    feature importances (explanations) from SHAP.
    """
    if model is None:
        return {"error": "Model not loaded. Please ensure 'churn_model.joblib' exists."}

    # Convert the input data into a pandas DataFrame
    # The model expects a DataFrame with specific column names
    data_point = pd.DataFrame({
        'recency': [user_data.recency],
        'frequency': [user_data.frequency],
        'engagement': [user_data.engagement]
    })

    # Get the churn probability from the model
    # predict_proba returns probabilities for [class_0, class_1]
    churn_probability = model.predict_proba(data_point)[0][1]

    # Get the feature importance explanations from the SHAP explainer
    explanations = get_feature_importance(data_point)

    # Convert NumPy types to native Python types for JSON serialization
    native_churn_probability = float(churn_probability)
    native_explanations = {k: float(v) for k, v in explanations.items()}

    # Return the results in a JSON response
    return {
        "churn_probability": native_churn_probability,
        "explanations": native_explanations
    }

# Optional: Add a root endpoint for basic API health check
@app.get("/")
def read_root():
    return {"message": "Welcome to the Churn Predictor API. Use the /predict endpoint to get predictions."}
