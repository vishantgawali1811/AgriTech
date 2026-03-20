# Crop Recommendation Streamlit App

This project provides a Streamlit interface for crop recommendation using two models:

- Gaussian Naive Bayes for the final recommended crop
- Random Forest for confidence insights and top-3 crop probabilities

## Features

- Predict a recommended crop from soil and weather inputs
- Show top-3 crop recommendations with probabilities
- Display model confidence score
- Provide soil pH analysis based on dataset averages
- Suggest fertilizer nutrients (N/P/K) based on data-driven comparison
- Explain why a crop was suggested using top Random Forest feature importances
- Retrain models directly from the app using the Retrain button

## Project Files

- app.py: Streamlit web application
- train_model.py: Optional training utility script
- Crop_recommendation.csv: Input dataset
- models/crop_model.joblib: Saved model artifact (auto-created)
- Untitled.ipynb: Notebook experiments and model exploration

## Setup

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Optional: train from script

```bash
python train_model.py
```

3. Run Streamlit app

```bash
streamlit run app.py
```

## Input Features

- N (Nitrogen)
- P (Phosphorus)
- K (Potassium)
- temperature
- humidity
- ph
- rainfall

## Model Artifact Behavior

- If models/crop_model.joblib exists, the app loads saved models and metrics.
- If no artifact exists (or it has an older schema), the app retrains and saves a new artifact.
- Press Retrain in the UI to refresh both models.
