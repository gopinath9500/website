# ===============================================================
# 🌦style Weather Predictor — Two Pages + Animated Text
# ===============================================================

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import time

# ---------------------------------------------------------------
# 🌈 Page Configuration
# ---------------------------------------------------------------
st.set_page_config(page_title="vsg Weather App", layout="centered")

# ---------------------------------------------------------------
# 🖼️ Function for typing effect
# ---------------------------------------------------------------
def chat_typing(text, delay=0.05, heading=False):
    placeholder = st.empty()
    typed = ""
    for char in text:
        typed += char
        if heading:
            placeholder.markdown(f"### {typed}")
        else:
            placeholder.write(typed)
        time.sleep(delay)

# ---------------------------------------------------------------
# 🏠 PAGE 1: Welcome Page
# ---------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":
    # 🌄 Background
    home_bg = """
    <style>
    [data-testid="stAppViewContainer"] {
        background-image: url('https://media.istockphoto.com/id/517188688/photo/mountain-landscape.jpg?s=612x612&w=0&k=20&c=A63koPKaCyIwQWOTFBRWXj_PwCrR4cEoOw2S9Q7yVl8=');
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }
    </style>
    """
    st.markdown(home_bg, unsafe_allow_html=True)

    # ✨ Welcome text ( typing effect)
    st.markdown("<br><br>", unsafe_allow_html=True)
    chat_typing("🌦 Welcome to the Smart Weather Prediction website!", 0.05, heading=True)
    time.sleep(0.5)
    chat_typing("🤖 Built using Machine Learning and Streamlit...", 0.05)
    chat_typing("📊 This app predicts the weather — Sunny, Cloudy or Rainy.", 0.05)
    chat_typing("💡 Enter your weather data and get instant prediction!", 0.05)

    st.markdown("<br><br>", unsafe_allow_html=True)
    if st.button("👉 Go to Prediction Page"):
        st.session_state.page = "predict"
        st.rerun()

# ---------------------------------------------------------------
# 🌦 PAGE 2: Weather Prediction Page
# ---------------------------------------------------------------
elif st.session_state.page == "predict":

    page_bg = """
    <style>
    [data-testid="stAppViewContainer"] {
        background-image: url("https://media.istockphoto.com/id/517188688/photo/mountain-landscape.jpg?s=612x612&w=0&k=20&c=A63koPKaCyIwQWOTFBRWXj_PwCrR4cEoOw2S9Q7yVl8=");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0);
    }
    </style>
    """
    st.markdown(page_bg, unsafe_allow_html=True)

    st.title("🌦Weather Prediction")
    st.write("Predict weather condition (Sunny, Cloudy, Rain) using Machine Learning")

    # Load dataset
    df = pd.read_csv("weather_data.csv")
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # Preprocess
    le = LabelEncoder()
    df["Weather_encoded"] = le.fit_transform(df["Weather"])
    X = df[["Temperature", "Humidity", "WindSpeed", "Pressure"]]
    y = df["Weather_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, "weather_model.pkl")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.write(f"✅ Model Accuracy: *{acc*100:.2f}%*")

    # User input
    st.subheader("☁ Try Your Own Prediction")
    temp = st.number_input("🌡 Temperature (°C)", 20, 45, 30)
    humidity = st.number_input("💧 Humidity (%)", 30, 100, 70)
    wind = st.number_input("🌬 Wind Speed (km/h)", 5, 25, 10)
    pressure = st.number_input("🌪 Pressure (hPa)", 1000, 1020, 1010)

    if st.button("🔮 Predict Weather"):
        model = joblib.load("weather_model.pkl")
        input_data = np.array([[temp, humidity, wind, pressure]])
        pred = model.predict(input_data)
        weather_result = le.inverse_transform(pred)[0]

        # Typing effect
        message = f"🌤 Predicted Weather: *{weather_result}*"
        placeholder = st.empty()
        typed = ""
        for ch in message:
            typed += ch
            placeholder.markdown(f"### {typed}")
            time.sleep(0.05)

        # Dynamic background
        if "sun" in weather_result.lower():
            bg_url = "https://img.goodfon.com/wallpaper/big/d/98/solnyshko-solnechnyy-den-nebo.webp"  # sunny
            icon = "☀️"
        elif "rain" in weather_result.lower():
            bg_url = "https://www.shutterstock.com/image-photo/blue-umbrella-under-heavy-rain-260nw-1453034405.jpg"  # rainy
            icon = "🌧️"
        else:
            bg_url = "https://www.rochesterfirst.com/wp-content/uploads/sites/66/2021/04/storm-466677_1920.jpg?w=900"  # cloudy
            icon = "☁️"

        new_bg = f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image: url("{bg_url}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """
        st.markdown(new_bg, unsafe_allow_html=True)

        st.markdown(
    f"""
    <div style='background-color:#cceeff; padding:15px; border-radius:10px; text-align:center'>
        <h3 style='color:006633; margin-bottom:5px;'>{icon} The weather looks <b>{weather_result}</b> today!</h3>
        <h4 style='color:#663300;'>Have a great day ahead ☀️🌦️</h4>
    </div>
    """,
    unsafe_allow_html=True
)

        #st.success(f"{icon} The weather looks *{weather_result}* today!")

    st.write("---")
    if st.button("⬅️ Back to Home Page"):
        st.session_state.page = "home"
        st.rerun()
