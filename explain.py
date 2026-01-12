import joblib
import shap
import pandas as pd

# Load the trained model
try:
    model = joblib.load('churn_model.joblib')
except FileNotFoundError:
    print("Model file 'churn_model.joblib' not found.")
    print("Please run train.py first to train and save the model.")
    exit()

# Load the dataset to use as background for the explainer
try:
    background_data = pd.read_csv('user_activity.csv').drop(columns=['user_id', 'churn'])
except FileNotFoundError:
    print("Data file 'user_activity.csv' not found.")
    print("Please run data_generator.py first to create the data.")
    exit()

# Use a sample of the data as the background dataset for SHAP
background_sample = shap.sample(background_data, 100)

# Create a SHAP explainer
explainer = shap.TreeExplainer(model, background_sample)

def get_feature_importance(data_point):
    """
    Computes SHAP values for a single prediction to explain feature contribution.

    Args:
        data_point (pd.DataFrame): A DataFrame with a single row of user data.
                                   Columns should be 'recency', 'frequency', 'engagement'.

    Returns:
        dict: A dictionary where keys are feature names and values are their SHAP values,
              explaining their contribution to the prediction for class 1 (churn).
    """
    if not isinstance(data_point, pd.DataFrame):
        raise TypeError("Input 'data_point' must be a pandas DataFrame.")

    # Calculate SHAP explanation for the data point
    # Using the __call__ method of the explainer is the modern approach
    explanation = explainer(data_point)

    # For binary classification, we are interested in the SHAP values for the "churn" class (class 1)
    # The .values attribute of the explanation object contains the SHAP values
    shap_values_for_churn = explanation.values[0, :, 1]

    # Create a dictionary mapping feature names to their SHAP values
    # The values are already numpy floats, which can be easily converted to native Python floats
    feature_importance = dict(zip(data_point.columns, shap_values_for_churn))

    return feature_importance

if __name__ == '__main__':
    # Create a sample data point that looks like a user likely to churn
    sample_user = pd.DataFrame({
        'recency': [250],
        'frequency': [5],
        'engagement': [0.1]
    })

    # Get the feature importance for the sample user
    importance = get_feature_importance(sample_user)

    # Get the model's prediction
    prediction_proba = model.predict_proba(sample_user)[0][1]

    print(f"Churn Prediction Probability: {prediction_proba:.4f}")
    print("\nFeature Importances (SHAP values) explaining the prediction:")
    for feature, value in importance.items():
        print(f"  - {feature}: {value:.4f}")
