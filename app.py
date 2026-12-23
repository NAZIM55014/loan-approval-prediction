
import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
with open("logistic_regression_model.pkl", "rb") as file:
    model = pickle.load(file)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 34px;
    font-weight: bold;
    color: #16365c;
}

.subtitle {
    color: #667085;
    font-size: 16px;
}

div.stButton > button {
    background-color: #174a7e;
    color: white;
    height: 48px;
    width: 100%;
    border-radius: 8px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #10365d;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🏦 Loan Approval Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Loan Eligibility Prediction</div>',
    unsafe_allow_html=True
)

st.divider()

st.info("Please enter the applicant details to predict the loan status.")

# ---------------- APPLICANT FORM ----------------
with st.form("loan_prediction_form"):

    st.subheader("👤 Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        loan_id = st.text_input("Loan ID", placeholder="LP001001")
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox(
            "Dependents", ["0", "1", "2", "3+"]
        )

    with col3:
        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )
        self_employed = st.selectbox(
            "Self Employed", ["No", "Yes"]
        )

    st.divider()

    st.subheader("💰 Financial Information")

    col4, col5, col6 = st.columns(3)

    with col4:
        applicant_income = st.number_input(
            "Applicant Income", min_value=0, value=5000
        )

    with col5:
        coapplicant_income = st.number_input(
            "Coapplicant Income", min_value=0, value=0
        )

    with col6:
        loan_amount = st.number_input(
            "Loan Amount", min_value=0, value=150
        )

    col7, col8, col9 = st.columns(3)

    with col7:
        loan_term = st.number_input(
            "Loan Amount Term (Months)",
            min_value=1,
            value=360
        )

    with col8:
        credit_history = st.selectbox(
            "Credit History", [1.0, 0.0]
        )

    with col9:
        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status"
    )

# ---------------- PREDICTION ----------------
if submitted:

    if not loan_id.strip():
        st.warning("Please enter Loan ID.")

    else:
        input_data = pd.DataFrame([{
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }])

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("📊 Loan Prediction Result")

        st.write("Application ID:", loan_id)

        if prediction == "Y":
            st.success("✅ Loan Approved (Predicted)")
        else:
            st.error("❌ Loan Not Approved (Predicted)")

        # Approval probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)

            if "Y" in classes:
                approval_probability = probabilities[
                    classes.index("Y")
                ]

                st.metric(
                    "Estimated Approval Probability",
                    f"{approval_probability * 100:.2f}%"
                )

# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "Loan Approval Prediction System | Machine Learning Project"
)
