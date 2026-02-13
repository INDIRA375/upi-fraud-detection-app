import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="UPI Fraud Detection", layout="centered")

# -------------------------------
# LOAD MODEL
# -------------------------------
try:
    model = joblib.load("../models/fraud_model.pkl")
except:
    st.error("Model file not found! Make sure fraud_model.pkl exists in models folder.")
    st.stop()

# -------------------------------
# LOGIN SYSTEM
# -------------------------------
def login():
    st.title("🔐 UPI Fraud Detection Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state["logged_in"] = True
            st.success("Login Successful")
        else:
            st.error("Invalid Credentials")

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login()

else:
    # -------------------------------
    # ADMIN DASHBOARD
    # -------------------------------
    st.sidebar.success("Logged in as Admin")
    st.title("📊 Admin Fraud Dashboard")

    st.write("Upload transaction file to detect fraud.")

    uploaded_file = st.file_uploader(
        "Upload Transactions File",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        # -------------------------------
        # READ FILE
        # -------------------------------
        try:
            if uploaded_file.name.endswith(".csv"):
                data = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(".xlsx"):
                data = pd.read_excel(uploaded_file)
            else:
                st.error("Unsupported file format.")
                st.stop()
        except Exception as e:
            st.error(f"Error reading file: {e}")
            st.stop()

        # -------------------------------
        # REQUIRED COLUMNS CHECK
        # -------------------------------
        required_columns = [
            "transaction_amount",
            "transaction_hour",
            "account_age_days",
            "num_transactions_last_24h",
            "failed_login_attempts",
            "location_change"
        ]

        if not all(col in data.columns for col in required_columns):
            st.error("Uploaded file does not contain required columns.")
            st.write("Required Columns:", required_columns)
            st.stop()

        data = data[required_columns]

        # -------------------------------
        # PREDICTIONS
        # -------------------------------
        predictions = model.predict(data)
        probabilities = model.predict_proba(data)[:, 1]

        data["Fraud_Prediction"] = predictions
        data["Risk_Score (%)"] = (probabilities * 100).round(2)

        st.subheader("🔍 Prediction Results")
        st.dataframe(data)

        # -------------------------------
        # ANALYTICS SECTION
        # -------------------------------
        st.subheader("📈 Fraud Analytics")

        total_transactions = len(data)
        fraud_cases = int(data["Fraud_Prediction"].sum())
        legit_cases = total_transactions - fraud_cases

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transactions", total_transactions)
        col2.metric("Fraud Cases", fraud_cases)
        col3.metric("Legitimate Cases", legit_cases)

        # Fraud Bar Chart
        fig, ax = plt.subplots()
        ax.bar(["Legitimate", "Fraud"], [legit_cases, fraud_cases])
        ax.set_title("Fraud vs Legitimate Transactions")
        st.pyplot(fig)

        # Download Results
        csv_download = data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇ Download Fraud Report",
            data=csv_download,
            file_name="fraud_detection_results.csv",
            mime="text/csv",
        )

        # Logout Button
        if st.button("Logout"):
            st.session_state["logged_in"] = False
            st.experimental_rerun()

