import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model_diabetes.pkl")
scaler = joblib.load("scaler.pkl")
gender_encoder = joblib.load("gender_encoder.pkl")
smoking_encoder = joblib.load("smoking_encoder.pkl")

st.set_page_config(
    page_title="Prediksi Penyakit Diabetes",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Prediksi Penyakit Diabetes")
st.write("Aplikasi ini memprediksi apakah seseorang berpotensi menderita diabetes berdasarkan data kesehatan.")

st.sidebar.header("Input Data")

gender = st.sidebar.selectbox(
    "Gender",
    gender_encoder.classes_
)

age = st.sidebar.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

hypertension = st.sidebar.selectbox(
    "Hypertension",
    [0,1]
)

heart_disease = st.sidebar.selectbox(
    "Heart Disease",
    [0,1]
)

smoking_history = st.sidebar.selectbox(
    "Smoking History",
    smoking_encoder.classes_
)

bmi = st.sidebar.number_input(
    "BMI",
    min_value=10.0,
    max_value=70.0,
    value=25.0
)

hba1c = st.sidebar.number_input(
    "HbA1c Level",
    min_value=3.0,
    max_value=15.0,
    value=5.5
)

glucose = st.sidebar.number_input(
    "Blood Glucose Level",
    min_value=50,
    max_value=400,
    value=100
)

if st.sidebar.button("Prediksi"):

    gender = gender_encoder.transform([gender])[0]
    smoking_history = smoking_encoder.transform([smoking_history])[0]

    data = pd.DataFrame([[
        gender,
        age,
        hypertension,
        heart_disease,
        smoking_history,
        bmi,
        hba1c,
        glucose
    ]], columns=[
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "smoking_history",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level"
    ])

    data = scaler.transform(data)

    prediksi = model.predict(data)[0]
    probabilitas = model.predict_proba(data)[0]

    st.subheader("Hasil Prediksi")

    if prediksi == 1:
        st.error("⚠️ Pasien Berpotensi Diabetes")
    else:
        st.success("✅ Pasien Tidak Berpotensi Diabetes")

    st.write(f"Probabilitas Tidak Diabetes : **{probabilitas[0]*100:.2f}%**")
    st.write(f"Probabilitas Diabetes : **{probabilitas[1]*100:.2f}%**")