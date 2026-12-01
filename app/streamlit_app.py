"""Web demo. Run with:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.predict import load_model, predict

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


st.title("Customer Churn Predictor")
try:
    bundle = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
st.caption(f"Model: {bundle['model_name']} | decision threshold: {bundle['threshold']:.2f}")

single, batch = st.tabs(["One customer", "Upload CSV"])

with single:
    a, b, c = st.columns(3)
    with a:
        st.subheader("Customer")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
    with b:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        if phone == "Yes":
            lines = st.selectbox("Multiple lines", ["No", "Yes"])
        else:
            lines = "No phone service"
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        addons = {}
        for col, label in [
            ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
            ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
            ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies"),
        ]:
            if internet == "No":
                addons[col] = "No internet service"
            else:
                addons[col] = st.selectbox(label, ["No", "Yes"])
    with c:
        st.subheader("Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)",
            "Credit card (automatic)"])
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0, step=1.0)
        total = st.number_input(
            "Total charges", 0.0, 15000.0, float(monthly * tenure), step=10.0)

    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": lines, "InternetService": internet, **addons,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }])
        result = predict(row, bundle).iloc[0]
        p = float(result.churn_probability)
        st.metric("Estimated churn probability", f"{p:.1%}")
        st.progress(p)
        if result.churn_prediction == "Yes":
            st.warning("At risk: consider a retention offer.")
        else:
            st.success("Below the risk threshold.")

with batch:
    st.write("Upload a CSV with the same columns as the training data (Churn not needed).")
    upload = st.file_uploader("Customer file", type="csv")
    if upload is not None:
        try:
            scored = predict(pd.read_csv(upload), bundle)
        except (ValueError, KeyError) as error:
            st.error(str(error))
        else:
            scored = scored.sort_values("churn_probability", ascending=False)
            st.dataframe(scored, width="stretch", hide_index=True)
            st.download_button(
                "Download predictions", scored.to_csv(index=False), "predictions.csv", "text/csv")
