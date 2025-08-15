import streamlit as st
import joblib
from pathlib import Path
from utils.preprocess import get_ui_schema, standardize_raw_input, normalize_input

utils_dir = Path(__file__).resolve().parent / "utils"
if not (utils_dir / "features_registry.json").exists() or not (utils_dir / "diseases.json").exists():
    st.write("⚠️ Missing registry files.")
    st.stop()

MODEL_PATHS = {
    "Stroke":   "models_saved/stroke_model.pkl",
    "Diabetes": "models_saved/diabetes_model.pkl",
    "Heart Disease":    "models_saved/heart_model.pkl"
}

@st.cache_resource
def load_model(path):
    return joblib.load(path)

st.title("Disease Risk Predictor")
st.sidebar.title("Select Disease")
disease = st.sidebar.radio("Disease", list(MODEL_PATHS.keys()), index=0)

try:
    model = load_model(MODEL_PATHS[disease])
except Exception as e:
    st.error(f"Failed to load model for {disease}: {e}")
    st.stop()

preprocessor = model.named_steps["prep"]
ui_schema = get_ui_schema(disease)

with st.form("input_form"):
    user_raw = {}
    for f in ui_schema:
        label = f"{f.get('icon','')}  {f['label']}"
        k = f['name']
        widget = f['widget']
        key = f"{disease}__{k}"
        choices = f.get("choices") or []

        if widget == "select":
            if choices:
                user_raw[k] = st.selectbox(label, choices, key=key, help=f.get("tooltip"))
            else:
                user_raw[k] = st.text_input(label, key=key, help=f.get("tooltip"))
        elif widget == "radio":
            user_raw[k] = st.radio(label, choices or ["No","Yes"], key=key, help=f.get("tooltip"))
        elif widget == "number":
            if f.get("required", False):
                min_val = f.get("min", 0)
                max_val = f.get("max", 99999)
                if isinstance(min_val, int) and isinstance(max_val, int):
                    user_raw[k] = st.number_input(label, min_value=int(min_val), max_value=int(max_val),
                                                  value=int(min_val), step=1, key=key, help=f.get("tooltip"))
                else:
                    user_raw[k] = st.number_input(label, min_value=float(min_val), max_value=float(max_val),
                                                  value=float(min_val), step=0.1, format="%.2f", key=key, help=f.get("tooltip"))
            else:
                user_raw[k] = st.text_input(label, key=key, help=f.get("tooltip"), placeholder="Leave blank if unknown")
        else:
            user_raw[k] = st.text_input(label, key=key, help=f.get("tooltip"))

    submitted = st.form_submit_button("Predict")

if submitted:
    std = standardize_raw_input(user_raw, disease)
    df = normalize_input(std, disease, model_preprocessor=preprocessor)

    missing_mask = df.isnull().iloc[0]
    if missing_mask.any():
        missing_cols = df.columns[missing_mask].tolist()
        col_to_label = {f['name']: f['label'] for f in ui_schema}
        missing_labels = [col_to_label.get(c, c) for c in missing_cols]
        st.error("Please fill required/valid values for: " + ", ".join(missing_labels))
    else:
        if not hasattr(model, "predict_proba"):
            st.error("Model does not support predict_proba.")
        else:
            try:
                probs = model.predict_proba(df)[0]
                prob = float(probs[1])
                st.metric(f"Risk of {disease}", f"{prob:.1%}")
            except Exception as e:
                st.exception(f"Prediction failed: {e}")
