from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Relative to this file, so it works on any computer
folder = Path(__file__).parent
model = joblib.load(folder / "knn_model.pkl")
scaler = joblib.load(folder / "scaler.pkl")

st.title("Penguin Species Predictor")
st.write("Enter the penguin's measurements, then press Predict Species.")

bill_length = st.number_input("Bill Length (mm)", 30.0, 65.0, 44.0, 0.1)
bill_depth = st.number_input("Bill Depth (mm)", 12.0, 23.0, 17.0, 0.1)
flipper_length = st.number_input("Flipper Length (mm)", 170.0, 235.0, 200.0, 1.0)
body_mass = st.number_input("Body Mass (g)", 2500.0, 6500.0, 4200.0, 50.0)

if st.button("Predict Species"):
    new_data = pd.DataFrame(
        [[bill_length, bill_depth, flipper_length, body_mass]],
        columns=scaler.feature_names_in_,
    )
    new_scaled = scaler.transform(new_data)
    species = model.predict(new_scaled)[0]
    st.success("Predicted species: " + species)
