import pandas as pd
import streamlit as st
from joblib import dump, load
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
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
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy


def validate_dataset(df: pd.DataFrame) -> None:
    missing_cols = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_cols:
        st.error(f"Dataset is missing required columns: {missing_cols}")
        st.stop()


def save_model(model: GaussianNB, accuracy: float) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump({"model": model, "accuracy": accuracy}, MODEL_PATH)


def load_or_train_model(df: pd.DataFrame):
    if MODEL_PATH.exists():
        artifact = load(MODEL_PATH)
        return artifact["model"], artifact.get("accuracy")

    model, accuracy = train_model(df)
    save_model(model, accuracy)
    return model, accuracy


def retrain_and_save(df: pd.DataFrame):
    model, accuracy = train_model(df)
    save_model(model, accuracy)
    load_or_train_model.clear()
    return model, accuracy


st.title("🌱 Crop Recommendation App")
st.write("Predict the best crop using soil nutrients and weather conditions.")

try:
    data = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

validate_dataset(data)
model, accuracy = load_or_train_model(data)

left, right = st.columns([3, 1])
with right:
    if st.button("Retrain", use_container_width=True):
        model, accuracy = retrain_and_save(data)
        st.success("Model retrained and saved.")

if accuracy is not None:
    st.caption(f"Model: Gaussian Naive Bayes | Validation Accuracy: {accuracy * 100:.2f}%")
else:
    st.caption("Model: Gaussian Naive Bayes | Loaded from saved artifact")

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
    prediction = model.predict(user_input)[0]
    st.success(f"Recommended Crop: {prediction}")
    with st.expander("Input summary"):
        st.dataframe(user_input, use_container_width=True)

st.divider()
with st.expander("View dataset sample"):
    st.dataframe(data.head(10), use_container_width=True)
