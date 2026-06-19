import streamlit as st
import pandas as pd
import pickle
import os

# ============================
# CONFIG
# ============================
st.set_page_config(
    page_title="Car Price AI",
    page_icon="🚗",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================
# CUSTOM CSS STYLE
# ============================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    h1 {
        color: #e94560 !important;
        text-align: center;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .subtitle {
        text-align: center;
        color: #a0a0a0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .card {
        background: rgba(255,255,255,0.05);
        border-radius: 20px;
        padding: 2rem;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    
    .prediction-box {
        background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 10px 40px rgba(0,176,155,0.3);
    }
    
    .prediction-text {
        font-size: 3rem;
        font-weight: 700;
        color: white;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .prediction-label {
        font-size: 1.2rem;
        color: rgba(255,255,255,0.9);
        margin-bottom: 0.5rem;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #e94560 0%, #ff6b6b 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 1rem 3rem;
        font-size: 1.2rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(233,69,96,0.4);
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(233,69,96,0.6);
    }
    
    .stSlider>div>div>div {
        background: #e94560 !important;
    }
    
    .stSelectbox>div>div {
        background: rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        color: white !important;
    }
    
    .stSlider>div>div>div>div {
        color: white !important;
    }
    
    .stMarkdown {
        color: #e0e0e0;
    }
    
    .footer {
        text-align: center;
        color: #888;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(255,255,255,0.1);
    }
    
    .emoji-big {
        font-size: 4rem;
        display: block;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .info-badge {
        display: inline-block;
        background: rgba(233,69,96,0.2);
        color: #e94560;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================
# LOAD MODEL & ENCODERS
# ============================
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model_voitures.pkl")
    return pickle.load(open(model_path, "rb"))

@st.cache_resource
def load_encoders():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    le_manufacturer = pickle.load(open(os.path.join(base_dir, "enc_manufacturer.pkl"), "rb"))
    le_fuel = pickle.load(open(os.path.join(base_dir, "enc_fuel.pkl"), "rb"))
    le_transmission = pickle.load(open(os.path.join(base_dir, "enc_transmission.pkl"), "rb"))
    return le_manufacturer, le_fuel, le_transmission

try:
    model = load_model()
    le_manufacturer, le_fuel, le_transmission = load_encoders()
except Exception as e:
    st.error(f"❌ Erreur chargement modèle : {e}")
    st.stop()

# ============================
# HEADER
# ============================
st.markdown('<div class="emoji-big">🚗</div>', unsafe_allow_html=True)
st.title("Car Price Predictor AI")
st.markdown('<p class="subtitle">Estime le prix de ta voiture en quelques secondes grâce au Machine Learning</p>', unsafe_allow_html=True)

# ============================
# INPUT CARD
# ============================
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🏭 Marque")
    manufacturer = st.selectbox("", le_manufacturer.classes_, label_visibility="collapsed")
    
    st.markdown("### ⛽ Carburant")
    fuel = st.selectbox("fuel", le_fuel.classes_, label_visibility="collapsed")

with col2:
    st.markdown("### ⚙️ Transmission")
    transmission = st.selectbox("trans", le_transmission.classes_, label_visibility="collapsed")
    
    st.markdown("### 📅 Année")
    year = st.slider("", 1990, 2026, 2015, label_visibility="collapsed")

st.markdown("### 📏 Kilométrage")
odometer = st.slider("km", 0, 300000, 50000, label_visibility="collapsed")

# Info badge
age = 2026 - year
st.markdown(f'<div class="info-badge">📊 Âge du véhicule : {age} ans</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ============================
# PREDICTION BUTTON
# ============================
st.markdown("<br>", unsafe_allow_html=True)

if st.button("💰 ESTIMER LE PRIX", use_container_width=True):
    
    with st.spinner("🤖 L'IA analyse les données..."):
        import time
        time.sleep(1)  # Petit effet de chargement
        
        data = pd.DataFrame([{
            "year": year,
            "odometer": odometer,
            "manufacturer": le_manufacturer.transform([manufacturer])[0],
            "fuel": le_fuel.transform([fuel])[0],
            "transmission": le_transmission.transform([transmission])[0]
        }])
        
        prediction = model.predict(data)[0]
    
    # ============================
    # RESULT DISPLAY
    # ============================
    st.markdown("""
        <div class="prediction-box">
            <div class="prediction-label">💰 PRIX ESTIMÉ</div>
    """, unsafe_allow_html=True)
    
    st.markdown(f'<div class="prediction-text">{prediction:,.0f} $</div>', unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("💵 Prix", f"{prediction:,.0f} $")
    with col2:
        st.metric("📅 Année", year)
    with col3:
        st.metric("📏 Km", f"{odometer:,}")

# ============================
# FOOTER
# ============================
st.markdown("""
    <div class="footer">
        <p>🚀 Projet Machine Learning - Car Price Prediction</p>
        <p style="font-size: 0.8rem; color: #666;">Propulsé par Streamlit & Scikit-Learn</p>
    </div>
""", unsafe_allow_html=True)