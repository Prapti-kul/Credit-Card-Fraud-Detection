import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load('fraud_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Fraud Detection", page_icon="🚨", layout="wide")

st.title("🚨 Credit Card Fraud Detection")
st.markdown("Enter transaction details to check fraud probability")

st.sidebar.header("Transaction Details")

amount = st.sidebar.number_input("Transaction Amount", min_value=0.0, value=149.62, step=10.0)
time = st.sidebar.number_input("Time (seconds)", min_value=0.0, value=0.0)

suspicious = st.sidebar.checkbox("Simulate Suspicious Transaction", value=False)

if st.sidebar.button("Check for Fraud"):
    columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    input_data = pd.DataFrame(np.zeros((1, 30)), columns=columns)
    
    input_data['Time'] = time
    input_data['Amount'] = amount
    
    if suspicious:
        # Stronger suspicious pattern
        np.random.seed(42)
        for i in range(1, 29):
            input_data[f'V{i}'] = np.random.uniform(3, 8) * np.random.choice([-1, 1])
    else:
        for i in range(1, 29):
            input_data[f'V{i}'] = np.random.normal(0, 0.5)
    
    input_scaled = input_data.copy()
    input_scaled[['Amount', 'Time']] = scaler.transform(input_data[['Amount', 'Time']])
    
    probability = float(model.predict_proba(input_scaled)[0][1])
    prediction = model.predict(input_scaled)[0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Fraud Probability", f"{probability:.2%}")
    
    with col2:
        if probability > 0.5:
            st.error("🚨 FRAUD DETECTED")
        else:
            st.success("✅ Legitimate Transaction")
    
    st.subheader("Risk Level")
    st.progress(min(probability, 1.0))
    
    if probability < 0.3:
        st.info("Low Risk")
    elif probability < 0.6:
        st.warning("Medium Risk")
    else:
        st.error("High Risk - Possible Fraud")

st.markdown("---")
st.caption("Fraud Detection Model | Built by Prapti Kulkarni")