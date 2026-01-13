from datetime import datetime
import streamlit as st
import pandas as pd
import joblib
import json

# -------------------------------
# Load Model and Class Mapping
# -------------------------------
model = joblib.load("model/best_intrusion_model.pkl")

# If you used manual mapping
CLASS_MAP = {
    "DDoS": 0,
    "Intrusion": 1,
    "Malware": 2
}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

# -------------------------------
# Streamlit App Layout
# -------------------------------
st.title("Intrusion Detection Prediction")
st.write("Enter the network parameters to predict the type of attack.")

# -------------------------------
# Example Input Fields
# -------------------------------
# Replace these fields with your dataset features
# For demonstration, let's assume numeric features: 'feature1', 'feature2', 'feature3'
Source_Port = st.number_input("Source Port", value=0.0)
Destination_Port = st.number_input("Destination Port", value=0.0)
Packet_Length = st.number_input("Packet Length", value=0.0)
Packet_Type = st.selectbox("Packet Type", options=["Control", "Data"])
Traffic_Type = st.selectbox("Traffic Type", options=["HTTP", "DNS", "FTP"])
Malware_Indicators = st.selectbox("Malware Indicators", options=["No detection", "IoC Detected"])
Anomaly_Scores = st.number_input("Anomaly Scores", value=0.0)
Alerts = st.selectbox("Alerts/Warnings", options=["no", "yes"])
Attack_Signature = st.selectbox("Attack Signature", options=["Known Pattern A", "Known Pattern B"])
Network_Segment = st.selectbox("Network Segment", options=["Segment A", "Segment B", "Segment C"])
Firewall_Logs = st.selectbox("Firewall Logs", options=["Log Data", "No Data"])
IDS_IPS_Alerts = st.selectbox("IDS/IPS Alerts", options=["Alert Data", "No Data"])
DateTime = st.datetime_input("Date & Time", value=datetime.now())

Year = DateTime.year
Month = DateTime.month
Day_of_Week = (DateTime.weekday() + 1) % 7   # Sunday=0
Hour = DateTime.hour

# Example categorical feature: 'protocol'
protocol = st.selectbox("Protocol", options=["TCP", "UDP", "ICMP"])

# Collect inputs into DataFrame
input_data = pd.DataFrame({
    "Source Port": [Source_Port],
    "Destination Port": [Destination_Port],
    "Protocol": [protocol],
    "Packet Length": [Packet_Length],
    "Packet Type": [Packet_Type],
    "Traffic Type": [Traffic_Type],
    "Malware Indicators": [Malware_Indicators],
    "Anomaly Scores": [Anomaly_Scores],
    "Alerts/Warnings": [Alerts],
    "Attack Signature": [Attack_Signature],
    "Network Segment": [Network_Segment],
    "Firewall Logs": [Firewall_Logs],
    "IDS/IPS Alerts": [IDS_IPS_Alerts],
    "Year": [Year],
    "Month": [Month],
    "DayOfWeek": [Day_of_Week],
    "Hour": [Hour]
})

# -------------------------------
# Predict Button
# -------------------------------
if st.button("Predict"):
    try:
        prediction_enc = model.predict(input_data)
        prediction = [INV_CLASS_MAP[p] for p in prediction_enc]
        st.success(f"Predicted Attack Type: {prediction[0]}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
