import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Live Weather Predictor", page_icon="⛅", layout="wide")

# --- COLOURFUL CSS ---
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    background-attachment: fixed;
}
div[data-testid="stMetric"], div[data-testid="stVerticalBlock"] > div {
    backdrop-filter: blur(10px);
}
.main-card {
    background: rgba(255,255,255,0.1);
    border-radius: 15px;
    padding: 20px;
    border: 1px solid rgba(255,255,255,0.2);
    box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
}
h1 { color: white !important; }
p, label { color: #e0e0ff !important; }
</style>
""", unsafe_allow_html=True)

st.title("Live Weather Predictor - ML ⛅")
st.markdown("**ML-powered 24h forecast • Live for any city • Updated just now**")

city = st.text_input("📍 Enter City", "Mumbai")

if st.button("✨ Predict", type="primary"):
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
    geo_res = requests.get(geo_url).json()
    
    if "results" not in geo_res:
        st.error("City nahi mila!")
    else:
        lat = geo_res["results"][0]["latitude"]
        lon = geo_res["results"][0]["longitude"]
        
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,wind_speed_10m,relative_humidity_2m&daily=temperature_2m_max,temperature_2m_min&timezone=auto"
        w_data = requests.get(weather_url).json()
        
        current_temp = w_data["current"]["temperature_2m"]
        humidity = w_data["current"]["relative_humidity_2m"]
        wind = w_data["current"]["wind_speed_10m"]
        
        col1, col2, col3 = st.columns(3)
        col1.metric(f"🌡️ Live in {city}", f"{current_temp}°C")
        col2.metric("💧 Humidity", f"{humidity}%")
        col3.metric("💨 Wind", f"{wind} km/h")

        daily_max = w_data["daily"]["temperature_2m_max"]
        days = np.array(range(len(daily_max))).reshape(-1, 1)
        
        model = LinearRegression()
        model.fit(days, daily_max)
        kal_temp = model.predict([[len(daily_max)]])[0]
        
        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric(label=f"Tomorrow's Predicted Max Temp", value=f"{round(kal_temp, 1)}°C", delta=f"{round(kal_temp - current_temp, 1)}°C from today")
        with c2:
            st.write("**Max Temperature Over Days - Next 7 Days**")
            df = pd.DataFrame({"Max Temp": daily_max})
            st.line_chart(df)
        st.balloons()
