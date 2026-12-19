import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("Credit Card Fraud Detection")
st.write("Upload a CSV of transactions in the creditcard.csv format and the model will flag suspected fraud.")

model = joblib.load("fraud_model.pkl")
amount_scaler = joblib.load("scaler.pkl")
time_scaler = joblib.load("time_scaler.pkl")

uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded is not None:
    data = pd.read_csv(uploaded)
    if "Class" in data.columns:
        data = data.drop("Class", axis=1)

    features = data.copy()
    features["Amount"] = amount_scaler.transform(features[["Amount"]])
    features["Time"] = time_scaler.transform(features[["Time"]])

    probs = model.predict_proba(features)[:, 1]
    data["Fraud Probability"] = probs
    data["Prediction"] = np.where(probs >= 0.5, "Fraud", "Normal")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(data))
    col2.metric("Flagged as Fraud", int((data["Prediction"] == "Fraud").sum()))
    col3.metric("Fraud Rate", f"{(data['Prediction'] == 'Fraud').mean() * 100:.2f}%")

    st.subheader("Flagged Transactions")
    st.dataframe(data[data["Prediction"] == "Fraud"])

    st.subheader("All Results")
    st.dataframe(data)
