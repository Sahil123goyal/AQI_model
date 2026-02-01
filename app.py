import streamlit as st
# import joblib
import numpy as np

model = joblib.load("aqi_model.pkl")
le = joblib.load("label_encoder.pkl")

st.title("🌫️ Air Quality Index Predictor")

st.write("Enter pollution values:")

pm25 = st.number_input("PM2.5")
pm10 = st.number_input("PM10")
no2  = st.number_input("NO2")
co   = st.number_input("CO")
so2  = st.number_input("SO2")
o3   = st.number_input("O3")

if st.button("Predict AQI"):
    data = np.array([[pm25, pm10, no2, co, so2, o3]])
    pred = model.predict(data)
    result = le.inverse_transform(pred)[0]
    st.success(f"AQI Category: {result}")

