import streamlit as st
import pandas as pd
import pickle

# Load model and scaler
with open("model.pickle", "rb") as f:
    model = pickle.load(f)

with open("scaler.pickle", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Student Performance Prediction")

st.title("🎓 Student Performance Prediction")

hours = st.number_input("Hours Studied", 0.0, 12.0, 5.0)
previous = st.number_input("Previous Scores", 0.0, 100.0, 70.0)
activities = st.selectbox("Extracurricular Activities", ["Yes", "No"])
sleep = st.number_input("Sleep Hours", 1.0, 12.0, 7.0)
papers = st.number_input("Sample Question Papers Practiced", 0, 20, 5)

if st.button("Predict"):

    data = pd.DataFrame({
    "Hours Studied":[hours],
    "Previous Scores":[previous],
    "Sleep Hours":[sleep],
    "Sample Question Papers Practiced":[papers],
    "Extracurricular Activities_No":[1 if activities=="No" else 0],
    "Extracurricular Activities_Yes":[1 if activities=="Yes" else 0]
})

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.success(f"Predicted Performance Index : {prediction[0]:.2f}")
