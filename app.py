# -----------------------------
# Import Libraries
# -----------------------------
import streamlit as st
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import datetime



# -----------------------------
# Session States
# -----------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_name" not in st.session_state:
    st.session_state.user_name = ""

if "history" not in st.session_state:
    st.session_state.history = []



    
# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.markdown("""
<style>

/* Main text */
html, body, [class*="css"]  {
    color: white;
}

/* Registration Page Heading */
.reg-title{
    color:#ff4b4b;
    font-size:40px;
    text-align:center;
    margin-bottom:10px;
}

/* Registration Subtitle */
.reg-subtitle{
    color:#ffffff;
    font-size:22px;
    text-align:center;
    margin-bottom:20px;
}

/* Patient Info Heading */
.patient-title{
    color:white;
    font-size:26px;
    margin-top:25px;
}

/* Prediction Result Heading */
.result-title{
    color:white !important;
    font-size:26px;
    margin-top:25px;
}

/* Probability Heading */
.prob-title{
    color:white !important;
    font-size:26px;
    margin-top:25px;
}

/* Medical Insight Heading */
.insight-title{
    color:white;
    font-size:26px;
    margin-top:25px;
}
            
/* Main Prediction Title */
.pred-title{
    color:white !important;
    font-size:38px;
    text-align:center;
    margin-bottom:15px;
}

/* Labels */
label {
    color: white !important;
    font-weight: 600;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: black !important;
}

/* Input text inside boxes */
input, textarea {
    color: black !important;
}

/* Dark overlay */
.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(0,0,0,0.45);
    z-index: -1;
}
            
</style>
            
""", unsafe_allow_html=True)


# -----------------------------
# Background Image
# -----------------------------
import base64
import os

def add_bg_from_local(image_file):

    

    if not os.path.exists(image_file):
        st.warning(f"Background image '{image_file}' not found.")
        return

    with open(image_file, "rb") as image:
        encoded = base64.b64encode(image.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )



# -----------------------------
# User Registration Section
# -----------------------------

if "registered" not in st.session_state:
    st.session_state.registered = False


def registration_page():
    add_bg_from_local("bg.png")

    st.markdown(
        """
        <h1 style='text-align:center;color:#e74c3c;'> Heart Disease Prediction System</h1>
        <h3 style='text-align:center;'>User Registration Dashboard</h3>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns([1,2,1])

    with col2:

        st.subheader("📝 Register to Continue")

      
        st.markdown("<p style='color:black;font-weight:600;'>👤 Full Name</p>", unsafe_allow_html=True)
        name = st.text_input("", key="name_input")

        st.markdown("<p style='color:black;font-weight:600;'>📧 Email Address</p>", unsafe_allow_html=True)
        email = st.text_input("", key="email_input")
       
        register = st.button("🚀 Register & Enter Dashboard")

        if register:

            if name == "" or email == "":
                st.warning("Please fill all fields")

            elif "@" not in email:
                st.warning("Enter a valid email address")

            else:
                st.session_state.logged_in = True
                st.session_state.user_name = name
                st.success(f"Welcome {name}!")
                st.rerun()


if not st.session_state.logged_in:
    registration_page()
    st.stop()

st.sidebar.title("🏥 Dashboard")

menu = st.sidebar.radio(
    "Navigation",
    ["Heart Prediction", "Patient History", "About Project"]
)

# Prediction page background
if menu == "Heart Prediction":
    add_bg_from_local("bg1.gif")

st.sidebar.write(f"Logged in as: **{st.session_state.user_name}**")
# -----------------------------
# Load Model
# -----------------------------
# -----------------------------
# Load Model Function
# -----------------------------
@st.cache_resource
def load_model():

    try:
        model = joblib.load("heart_disease_model.pkl")
        scaler = joblib.load("heart_scaler.pkl")
        return model, scaler

    except Exception as e:
        st.error(f"⚠️ Model Loading Error: {e}")
        st.stop()
model, scaler = load_model()
# -----------------------------
# Page Title
# -----------------------------
st.markdown('<div class="pred-title">❤️ AI Heart Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown(
"""
<p style='color:white; font-size:18px; text-align:center;'>
This tool predicts the <b>probability of heart disease</b> based on patient medical data.
Enter patient details below and click <b>Predict</b>.
</p>
""",
unsafe_allow_html=True
)

st.markdown("---")

# -----------------------------
# Input Section
# -----------------------------
st.markdown('<div class="patient-title">🧾 Patient Medical Information</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 20, 100, 45)

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [
            "0 - Typical Angina",
            "1 - Atypical Angina",
            "2 - Non-anginal Pain",
            "3 - Asymptomatic"
        ]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        80, 200, 120
    )

    chol = st.number_input(
        "Cholesterol (mg/dl)",
        100, 600, 200
    )

with col2:
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        ["No", "Yes"]
    )

    restecg = st.selectbox(
        "Resting ECG Results",
        [
            "0 - Normal",
            "1 - ST-T abnormality",
            "2 - Left ventricular hypertrophy"
        ]
    )

    thalach = st.number_input(
        "Maximum Heart Rate Achieved",
        60, 220, 150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        ["No", "Yes"]
    )

with col3:

    oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        0.0, 6.0, 1.0
    )

    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        [
            "0 - Upsloping",
            "1 - Flat",
            "2 - Downsloping"
        ]
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0,1,2,3]
    )

    thal = st.selectbox(
        "Thalassemia",
        [
            "1 - Normal",
            "2 - Fixed Defect",
            "3 - Reversible Defect"
        ]
    )

st.markdown("---")

# -----------------------------
# Convert Inputs
# -----------------------------
sex = 1 if sex == "Male" else 0
fbs = 1 if fbs == "Yes" else 0
exang = 1 if exang == "Yes" else 0

cp = int(cp.split(" ")[0])
restecg = int(restecg.split(" ")[0])
slope = int(slope.split(" ")[0])
thal = int(thal.split(" ")[0])

# -----------------------------
# Prediction Button
# -----------------------------
predict = st.button("🔍 Predict Heart Disease Risk")

# -----------------------------
# Prediction Logic
# -----------------------------
if predict:

    if model is None or scaler is None:
        st.error("Model or scaler not loaded properly.")
        st.stop()

    input_data = np.array([[age,sex,cp,trestbps,chol,fbs,
                            restecg,thalach,exang,
                            oldpeak,slope,ca,thal]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    risk_percent = probability[0][0] * 100
    healthy_percent = probability[0][1] * 100

    st.markdown("---")
    st.markdown('<div class="result-title">📊 Prediction Results</div>', unsafe_allow_html=True)

    colA, colB = st.columns([2,1])

# -----------------------------
# Result Message
# -----------------------------
    with colA:

        if risk_percent < 30:
            st.success("🟢 LOW RISK of Heart Disease")

        elif risk_percent < 70:
            st.warning("🟡 MODERATE RISK of Heart Disease")

        else:
            st.error("🔴 HIGH RISK of Heart Disease")

        st.markdown(
    f"<h3 style='color:white;'>Heart Disease Probability: {risk_percent:.2f}%</h3>",
    unsafe_allow_html=True
)

# -----------------------------
# Interactive Gauge Meter
# -----------------------------
    with colB:

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_percent,
            number={'suffix': "%"},
            title={'text': "Risk Level"},
            gauge={
                'axis': {'range': [0,100]},
                'bar': {'color': "darkred"},
                'steps': [
                    {'range':[0,30],'color':"#2ecc71"},
                    {'range':[30,70],'color':"#f1c40f"},
                    {'range':[70,100],'color':"#e74c3c"}
                ]
            }
        ))

        st.plotly_chart(gauge, use_container_width=True)

# -----------------------------
# Probability Comparison Chart
# -----------------------------
    st.markdown('<div class="prob-title">📈 Prediction Probability</div>', unsafe_allow_html=True)

    prob_data = {
        "Category":["No Heart Disease","Heart Disease"],
        "Probability":[healthy_percent,risk_percent]
    }

    fig = px.bar(
        prob_data,
        x="Category",
        y="Probability",
        color="Category",
        color_discrete_sequence=["#2ecc71","#e74c3c"],
        text="Probability"
    )

    fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')

    fig.update_layout(
        yaxis_range=[0,100],
        title="Prediction Confidence",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Medical Insight Section
# -----------------------------
    st.markdown("---")
    st.markdown('<div class="insight-title">🧠 Medical Insight</div>', unsafe_allow_html=True)

    insights = []

    if chol > 240:
        insights.append("High cholesterol increases heart disease risk.")

    if trestbps > 130:
        insights.append("High resting blood pressure detected.")

    if oldpeak > 2:
        insights.append("High ST depression indicates possible heart stress.")

    if thalach < 100:
        insights.append("Low maximum heart rate may indicate heart issues.")

    if len(insights) == 0:
        st.success("No major risk indicators detected in input data.")

    else:
        for i in insights:
            st.warning(i)