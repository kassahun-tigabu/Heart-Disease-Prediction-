import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model and preprocessors
le_dict = joblib.load('label_encoders.joblib')
preprocessor = joblib.load('preprocessor.joblib')
model = joblib.load('baseline_rf_model.joblib')  # Updated to Random Forest model
feature_names = joblib.load('feature_names.joblib')

# Streamlit app
st.title("Heart Disease Prediction")
st.write("Enter the patient's details to predict the likelihood of heart disease.")

# Create input fields for the 11 features
with st.form("patient_form"):
    st.header("Patient Details")
    
    # Numerical features
    age = st.number_input("Age (years)", min_value=0, max_value=120, value=50)
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0.0, max_value=300.0, value=140.0)
    cholesterol = st.number_input("Cholesterol (mm/dl)", min_value=0.0, max_value=600.0, value=200.0)
    max_hr = st.number_input("Maximum Heart Rate (bpm)", min_value=0.0, max_value=250.0, value=150.0)
    oldpeak = st.number_input("Oldpeak (mm)", min_value=-5.0, max_value=10.0, value=1.5)

    # Categorical features
    sex = st.selectbox("Sex", options=["M", "F"], index=0)
    chest_pain_type = st.selectbox("Chest Pain Type", options=["ATA", "NAP", "ASY", "TA"], index=2)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], index=0)
    resting_ecg = st.selectbox("Resting ECG", options=["Normal", "ST", "LVH"], index=0)
    exercise_angina = st.selectbox("Exercise-Induced Angina", options=["Y", "N"], index=1)
    st_slope = st.selectbox("ST Slope", options=["Up", "Flat", "Down"], index=1)

    # Submit button
    submitted = st.form_submit_button("Predict")

# Process input and predict
if submitted:
    # Create DataFrame from input
    input_data = {
        'Age': age,
        'Sex': sex,
        'ChestPainType': chest_pain_type,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'RestingECG': resting_ecg,
        'MaxHR': max_hr,
        'ExerciseAngina': exercise_angina,
        'Oldpeak': oldpeak,
        'ST_Slope': st_slope
    }
    input_df = pd.DataFrame([input_data])

    # Apply Label Encoding
    input_encoded = input_df.copy()
    for feature in ['Sex', 'FastingBS', 'ExerciseAngina']:
        try:
            input_encoded[feature] = le_dict[feature].transform(input_df[feature])
        except ValueError:
            st.error(f"Invalid value for {feature}. Please select a valid option.")
            st.stop()

    # Transform input data
    input_transformed = preprocessor.transform(input_encoded)
    input_transformed_df = pd.DataFrame(input_transformed, columns=feature_names)

    # Predict using Random Forest model
    prediction = model.predict(input_transformed_df)[0]
    probability = model.predict_proba(input_transformed_df)[0, 1]

    # Interpret result
    result = "🖤 Heart Disease" if prediction == 1 else " No Heart Disease"
    confidence = probability if prediction == 1 else 1 - probability

    # Display result
    st.header("Prediction Result")
    st.write(f"**Prediction**: {result}")
    st.write(f"**Probability of {result}**: {confidence*100:.2f}%")
    st.write("**Interpretation**:")
    if prediction == 1:
        st.write("The model predicts that this individual is likely to have heart disease. "
                 "Please consult a medical professional for a thorough evaluation.")
    else:
        st.write("The model predicts that this individual is unlikely to have heart disease. "
                 "However, regular check-ups with a healthcare provider are recommended.")