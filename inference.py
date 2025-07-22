import joblib
import pandas as pd
from utils.preproccess import normalize_input


MODEL_PATHS = {
    "stroke": "models_saved/stroke_model.pkl",
    "diabetes": "models_saved/diabetes_model.pkl",
    "heart": "models_saved/heart_model.pkl",
    # add more as needed
}

def get_model(disease):
    if disease not in MODEL_PATHS:
        raise ValueError("Model not available for this disease.")
    return joblib.load(MODEL_PATHS[disease])

def collect_input_columns(model):
    # Get column names from the preprocessor
    preprocessor = model.named_steps["prep"]
    transformers = preprocessor.transformers_
    
    columns = []
    for name, transformer, feature_names in transformers:
        columns.extend(feature_names)
    return columns

def manual_input_input(columns):
    values = {}
    for col in columns:
        val = input(f"{col}: ")
        try:
            val = float(val)
        except ValueError:
            pass  # keep as string if not floatable
        values[col] = val
    return pd.DataFrame([values])

if __name__ == "__main__":
    disease = input("Enter disease name (e.g., 'stroke', 'diabetes'): ").strip().lower()
    model = get_model(disease)
    expected_features = model.named_steps["prep"].feature_names_in_

    # Prompt user
    user_input = {}
    print(f"\nPlease enter values for the following fields:")
    for feature in expected_features:  # assume this is fetched from training metadata or schema
        val = input(f"{feature}: ")
        user_input[feature] = val

    # Normalize input
    processed = normalize_input(user_input, disease)

    # Convert to DataFrame
    sample_input = pd.DataFrame([processed])

    # Predict
    proba = model.predict_proba(sample_input)[0, 1]
    print(f"Predicted probability of {disease}: {proba:.4f}")