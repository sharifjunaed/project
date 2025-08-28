import streamlit as st
import numpy as np
import pickle

# Load trained model & scaler
with open("diabetes_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

st.title("🩺 Diabetes Prediction Web App")
st.write("Enter patient details below to predict diabetes risk.")

# Input fields
pregnancies = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose Level", 0, 300, 120)
blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
insulin = st.number_input("Insulin Level", 0, 900, 80)
bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
age = st.number_input("Age", 0, 120, 30)

# Prediction button
if st.button("Predict"):
    features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                          insulin, bmi, dpf, age]])
    features = scaler.transform(features)
    prediction = model.predict(features)[0]

    if prediction == 1:
        st.error("⚠️ High Risk: This patient is likely to have Diabetes.")
    else:
        st.success("✅ Low Risk: This patient is unlikely to have Diabetes.")
