import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Car Price AI",
    page_icon="🚗",
    layout="centered"
)

@st.cache_resource
def load_model():
    return pickle.load(open("model_voitures.pkl", "rb"))

@st.cache_resource
def load_encoders():
    le_manufacturer = pickle.load(open("enc_manufacturer.pkl", "rb"))
    le_fuel = pickle.load(open("enc_fuel.pkl", "rb"))
    le_transmission = pickle.load(open("enc_transmission.pkl", "rb"))
    return le_manufacturer, le_fuel, le_transmission

model = load_model()
le_manufacturer, le_fuel, le_transmission = load_encoders()



st.title("🚗 Car Price Predictor AI")
st.write("Estime le prix d'une voiture avec Machine Learning")
st.markdown("---")

# ----------------------------
# INPUTS
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    manufacturer = st.selectbox("🏭 Marque", le_manufacturer.classes_)
    fuel = st.selectbox("⛽ Carburant", le_fuel.classes_)

with col2:
    transmission = st.selectbox("⚙️ Transmission", le_transmission.classes_)
    year = st.slider("📅 Année", 1990, 2026, 2015)

odometer = st.slider("📏 Kilométrage (km)", 0, 300000, 50000)

st.markdown("---")

# ----------------------------
# PREDICTION
# ----------------------------
if st.button("💰 Estimer le prix"):

    data = pd.DataFrame([{
        "year": year,
        "odometer": odometer,
        "manufacturer": le_manufacturer.transform([manufacturer])[0],
        "fuel": le_fuel.transform([fuel])[0],
        "transmission": le_transmission.transform([transmission])[0]
    }])

    prediction = model.predict(data)[0]

    # ----------------------------
    # RESULT DISPLAY
    # ----------------------------
    st.success(f"💰 Prix estimé : {prediction:,.0f} $")

    st.metric(label="Prix estimé", value=f"{prediction:,.0f} $")

# ----------------------------
# FOOTER
# ----------------------------
st.markdown("---")
st.caption("Projet Machine Learning - Car Price Prediction 🚗")

import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model():
    model_path = os.path.join(BASE_DIR, "model_voitures.pkl")
    return pickle.load(open(model_path, "rb"))