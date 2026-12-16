import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_predictive_maintenance_model_v1.joblib")
model = joblib.load(model_path)

st.title("Engine Predictive Maintenance App")
st.write("""
This application predicts whether an engine is **Healthy** or **Faulty (needs maintenance)**
from its sensor readings. Enter the current sensor values below to get a prediction.
""")

engine_rpm = st.number_input("Engine RPM", 0.0, 5000.0, 746.0, 1.0)
lub_oil_pressure = st.number_input("Lub Oil Pressure (bar/kPa)", 0.0, 10.0, 3.16, 0.01)
fuel_pressure = st.number_input("Fuel Pressure (bar/kPa)", 0.0, 25.0, 6.20, 0.01)
coolant_pressure = st.number_input("Coolant Pressure (bar/kPa)", 0.0, 10.0, 2.17, 0.01)
lub_oil_temp = st.number_input("Lub Oil Temperature (°C)", 50.0, 120.0, 76.8, 0.1)
coolant_temp = st.number_input("Coolant Temperature (°C)", 40.0, 250.0, 78.3, 0.1)

# Column names must match the training data exactly
input_data = pd.DataFrame([{
    "Engine rpm": engine_rpm,
    "Lub oil pressure": lub_oil_pressure,
    "Fuel pressure": fuel_pressure,
    "Coolant pressure": coolant_pressure,
    "lub oil temp": lub_oil_temp,
    "Coolant temp": coolant_temp,
}])

if st.button("Predict Engine Condition"):
    prediction = model.predict(input_data)[0]
    fault_probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error("The model predicts the engine is **Faulty – maintenance recommended**")
    else:
        st.success("The model predicts the engine is **Healthy – operating normally**")

    st.write(f"Probability of fault: **{fault_probability:.1%}**")
