
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Loan Eligibility Predictor For Grindcash",
    page_icon="st.image("")",
    layout="centered"
)

# Load the trained model
MODEL_PATH = Path(__file__).parent / "models" / "loan_eligibility_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
    

try:
    model = load_model()
except Exception as error:
    st.error("Unable to load the prediction model.")
    st.caption(f"Technical detail: {error}")
    st.stop()

# Application heading
st.title(" Grind Cash Limited")

st.write(
    "Enter the applicant's information below to predict "
    "the likely loan approval outcome based on historical record."
)

st.info(
    "This app mainly is For the purpose of investing and saving 
    in our Grind Cash loan app."
)

# Applicant information form
with st.form("loan_application_form"):

    st.subheader("Personal Information")

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Marital Status",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Number of Dependents",
        ["0", "1", "2", "3"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    st.subheader("Financial Information")

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0.0,
        value=5000.0,
        step=500.0
    )

    coapplicant_income = st.number_input(
        "Co-applicant Income",
        min_value=0.0,
        value=0.0,
        step=500.0
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0.0,
        value=150.0,
        step=10.0
    )

    loan_term = st.number_input(
        "Loan Term (Months)",
        min_value=1,
        value=360,
        step=12
    )

    credit_history = st.selectbox(
        "Credit History",
        ["Yes", "No"]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

    submitted = st.form_submit_button(
        "Predict Loan Eligibility",
        use_container_width=True
    )

# Make prediction
if submitted:

    input_data = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": float(loan_term),
        "Credit_History": 1.0 if credit_history == "Yes" else 0.0,
        "Property_Area": property_area
    }

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Result")

    if prediction == "Y":
        st.success("Predicted Outcome: Loan Approved")
        st.write(
            "The model predicts an approval outcome "
            "based on savings and investment using old records."
        )
    else:
        st.error("Predicted Outcome: Loan Not Approved")
        st.write(
            "The model predicts a rejection outcome "
            "based on savings and investment using old records."
        )

    st.caption(
        "This is an experimental machine learning prediction, "
        "done as a portfolio project."
    )

# Footer
st.divider()
st.caption("Developed as a Tech4Youth Machine Learning Capstone Project.")
  
