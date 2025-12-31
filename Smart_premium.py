import streamlit as st
import pandas as pd
import pickle
import sklearn

# Load trained model
model = pickle.load(open("Smartpremium.pkl","rb"))

st.set_page_config(page_title="Insurance Premium Prediction", layout="wide")

st.title("🏦 Insurance Premium Prediction App")

st.markdown("Enter customer details to predict **Insurance Premium Amount**")

# -----------------------------
# User Input Section
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    annual_income = st.number_input("Annual Income", min_value=0, value=500000)
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    dependents = st.number_input("Number of Dependents", min_value=0, value=0)

with col2:
    education = st.selectbox("Education Level", ["Bachelor", "Master", "High School", "PhD"])
    occupation = st.selectbox("Occupation", [ "SelfEmployed", "Employed", "Unemployed"])
    health_score = st.slider("Health Score", 0, 100, 70)
    location = st.selectbox("Location", ["Urban", "Rural","Suburban"])
    policy_type = st.selectbox("Policy Type", ["Premium", "Comprehensive", "Basic"])

with col3:
    previous_claims = st.number_input("Previous Claims", min_value=0, value=0)
    vehicle_age = st.number_input("Vehicle Age", min_value=0, value=20)
    credit_score = st.slider("Credit Score", min_value=300, value=900)
    insurance_duration = st.number_input("Insurance Duration (Years)", min_value=1, value=10)
    customer_feedback = st.selectbox("Customer Feedback", ["Poor", "Average", "Good",])

# Additional Inputs
col4, col5, col6 = st.columns(3)

with col4:
    smoking_status = st.selectbox("Smoking Status", ["Yes", "No"])
    exercise_frequency = st.selectbox("Exercise Frequency", ["Weekly", "Monthly", "Daily", "Rarely"])

with col5:
    property_type = st.selectbox("Property Type", ["House", "Apartment",  "Condo"])
    start_year = st.number_input("Start Year", min_value=2000, max_value=2035, value=2024)
    start_month = st.number_input("Start Month", min_value=1, max_value=12, value=1)

with col6:
    start_day = st.number_input("Start Day", min_value=1, max_value=31, value=1)
    start_hour = st.number_input("Start Hour", min_value=0, max_value=23, value=10)

# -----------------------------
# Create Input DataFrame
# -----------------------------
input_data = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Annual Income": annual_income,
    "Marital Status": marital_status,
    "Number of Dependents": dependents,
    "Education Level": education,
    "Occupation": occupation,
    "Health Score": health_score,
    "Location": location,
    "Policy Type": policy_type,
    "Previous Claims": previous_claims,
    "Vehicle Age": vehicle_age,
    "Credit Score": credit_score,
    "Insurance Duration": insurance_duration,
    "Customer Feedback": customer_feedback,
    "Smoking Status": smoking_status,
    "Exercise Frequency": exercise_frequency,
    "Property Type": property_type,
    "Start_Year": start_year,
    "Start_Month": start_month,
    "Start_Day": start_day,
    "Start_Hour": start_hour
}])



# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Premium"):

    # Encode categorical columns
    for col in input_data.select_dtypes(include='object').columns:
        input_data[col] = input_data[col].astype('category').cat.codes

    prediction = model.predict(input_data)

    st.success(f"💰 Predicted Premium Amount: ₹ {prediction[0]:,.2f}")


# -----------------------------
# Debug Section (Optional)
# -----------------------------
with st.expander("🔍 View Input Data"):
    st.dataframe(input_data)
