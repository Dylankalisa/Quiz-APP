# Churn Predictor API

This repository contains a complete, end-to-end machine learning service for churn prediction. It includes scripts for synthetic data generation, model training, prediction explanation, and a serving API.

## Features

- **Synthetic Data Generation**: `data_generator.py` creates a CSV file with realistic user activity data.
- **Model Training**: `train.py` trains a Random Forest classifier and includes a baseline comparison to demonstrate the model's value.
- **Explainability**: `explain.py` uses SHAP to explain the model's predictions.
- **API Server**: `app.py` provides a FastAPI endpoint to serve predictions and explanations.

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Data and Train the Model

```bash
python data_generator.py
python train.py
```

### 3. Run the API Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

## API Usage

Send a `POST` request to the `/predict` endpoint with the user's data:

```bash
curl -X POST "http://0.0.0.0:8000/predict" \
-H "Content-Type: application/json" \
-d '{"recency": 200, "frequency": 10, "engagement": 0.15}'
```

The API will respond with the churn probability, a risk level, and a dictionary of SHAP values explaining the prediction.

## Configuration

### Risk Level Thresholds

The risk levels ("Low", "Medium", "High") can be configured using the following environment variables:

- `RISK_THRESHOLD_LOW`: The threshold for "Low" risk (default: 0.3)
- `RISK_THRESHOLD_HIGH`: The threshold for "High" risk (default: 0.7)

Example of running the server with custom thresholds:

```bash
RISK_THRESHOLD_LOW=0.4 RISK_THRESHOLD_HIGH=0.8 uvicorn app:app --host 0.0.0.0 --port 8000
```
