from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
DATA_PATH = Path("Crop_recommendation.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "crop_model.joblib"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump({"model": model, "accuracy": accuracy}, MODEL_PATH)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
