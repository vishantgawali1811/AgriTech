# Crop Recommendation Streamlit App

This project provides a Streamlit interface for crop recommendation using a Gaussian Naive Bayes model.

## Files

- app.py: Streamlit application
- train_model.py: Train and save the model artifact
- Crop_recommendation.csv: Input dataset
- models/crop_model.joblib: Saved model artifact (created after training)

## Setup

1. Install dependencies:

   pip install -r requirements.txt

2. Train and save model (optional, app can auto-train):

   python train_model.py

3. Run the Streamlit app:

   streamlit run app.py

## Input Features

- N
- P
- K
- temperature
- humidity
- ph
- rainfall

## Notes

- If models/crop_model.joblib exists, the app loads it.
- If not, the app trains automatically and stores a model artifact.
- The Retrain button in the app updates the saved model.
