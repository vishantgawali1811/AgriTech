import pandas as pd
import streamlit as st
from joblib import dump, load
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Crop Recommendation", page_icon="🌱", layout="centered")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
DATA_PATH = "Crop_recommendation.csv"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "crop_model.joblib"


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def train_models(_df: pd.DataFrame):
    X = _df[FEATURE_COLUMNS]
    y = _df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    nb_pred = nb_model.predict(X_test)
    rf_pred = rf_model.predict(X_test)
    nb_accuracy = accuracy_score(y_test, nb_pred)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    return nb_model, rf_model, nb_accuracy, rf_accuracy


def validate_dataset(df: pd.DataFrame) -> None:
    missing_cols = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_cols:
        st.error(f"Dataset is missing required columns: {missing_cols}")
        st.stop()


def save_models(nb_model: GaussianNB, rf_model: RandomForestClassifier, nb_accuracy: float, rf_accuracy: float) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump(
        {
            "nb_model": nb_model,
            "rf_model": rf_model,
            "nb_accuracy": nb_accuracy,
            "rf_accuracy": rf_accuracy,
        },
        MODEL_PATH,
    )


def load_or_train_models(df: pd.DataFrame):
    if MODEL_PATH.exists():
        artifact = load(MODEL_PATH)
        if "nb_model" in artifact and "rf_model" in artifact:
            return (
                artifact["nb_model"],
                artifact["rf_model"],
                artifact.get("nb_accuracy"),
                artifact.get("rf_accuracy"),
            )

    nb_model, rf_model, nb_accuracy, rf_accuracy = train_models(df)
    save_models(nb_model, rf_model, nb_accuracy, rf_accuracy)
    return nb_model, rf_model, nb_accuracy, rf_accuracy


def retrain_and_save(df: pd.DataFrame):
    nb_model, rf_model, nb_accuracy, rf_accuracy = train_models(df)
    save_models(nb_model, rf_model, nb_accuracy, rf_accuracy)
    load_or_train_models.clear()
    return nb_model, rf_model, nb_accuracy, rf_accuracy


st.title("🌱 Crop Recommendation App")
st.write("Predict the best crop using soil nutrients and weather conditions.")

try:
    data = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

validate_dataset(data)
nb_model, rf_model, nb_accuracy, rf_accuracy = load_or_train_models(data)

left, right = st.columns([3, 1])
with right:
    if st.button("Retrain", use_container_width=True):
        nb_model, rf_model, nb_accuracy, rf_accuracy = retrain_and_save(data)
        st.success("Model retrained and saved.")

if nb_accuracy is not None and rf_accuracy is not None:
    st.caption(
        f"Naive Bayes Accuracy: {nb_accuracy * 100:.2f}% | Random Forest Accuracy: {rf_accuracy * 100:.2f}%"
    )
else:
    st.caption("Models loaded from saved artifact")

st.subheader("Enter Input Values")

col1, col2 = st.columns(2)

with col1:
    n_val = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0, step=1.0)
    p_val = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0, step=1.0)
    k_val = st.number_input("Potassium (K)", min_value=0.0, value=43.0, step=1.0)
    temp_val = st.number_input("Temperature (C)", value=20.88, step=0.1)

with col2:
    humidity_val = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.1)
    ph_val = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
    rainfall_val = st.number_input("Rainfall (mm)", min_value=0.0, value=202.93, step=0.1)

if st.button("Recommend Crop", type="primary"):
    user_input = pd.DataFrame(
        [[n_val, p_val, k_val, temp_val, humidity_val, ph_val, rainfall_val]],
        columns=FEATURE_COLUMNS,
    )
    nb_prediction = nb_model.predict(user_input)[0]
    st.success(f"Recommended Crop: {str(nb_prediction).capitalize()}")

    probs = rf_model.predict_proba(user_input)[0]
    classes = rf_model.classes_
    top3_idx = probs.argsort()[-3:][::-1]

    top3_rows = []
    for i in top3_idx:
        percentage = float(probs[i] * 100)
        if percentage < 0.01:
            percentage = 0.01
        top3_rows.append({"Crop": str(classes[i]).capitalize(), "Probability (%)": round(percentage, 2)})

    st.subheader("Top Crop Recommendations")
    st.table(pd.DataFrame(top3_rows))

    confidence = float(probs[top3_idx[0]])
    st.info(f"Model Confidence: {confidence * 100:.2f}%")

    ph_mean = float(data["ph"].mean())
    if abs(ph_val - ph_mean) < 0.2:
        soil_message = "Soil pH is close to optimal range"
    elif ph_val < ph_mean:
        soil_message = "Soil is slightly acidic compared to dataset"
    else:
        soil_message = "Soil is slightly alkaline compared to dataset"
    st.write(f"Soil Analysis: {soil_message}")

    n_mean = float(data["N"].mean())
    p_mean = float(data["P"].mean())
    k_mean = float(data["K"].mean())
    suggestions = []
    if n_val < n_mean:
        suggestions.append("Nitrogen")
    if p_val < p_mean:
        suggestions.append("Phosphorus")
    if k_val < k_mean:
        suggestions.append("Potassium")

    if suggestions:
        st.write(f"Fertilizer Suggestion: Consider adding {', '.join(suggestions)}")
    else:
        st.write("Fertilizer Suggestion: Nutrient levels are balanced")

    feature_names = data[FEATURE_COLUMNS].columns
    importances = rf_model.feature_importances_
    top_features_idx = np.argsort(importances)[-3:][::-1]
    reasons = [f"{feature_names[i]} strongly influenced the prediction" for i in top_features_idx]
    st.write("Why this crop?")
    for reason in reasons:
        st.write(f"- {reason}")

    with st.expander("Input summary"):
        st.dataframe(user_input, use_container_width=True)

st.divider()
with st.expander("View dataset sample"):
    st.dataframe(data.head(10), use_container_width=True)
