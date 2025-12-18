import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Taxi Trip Price Prediction",
    page_icon="🚖",
    layout="centered"
)

# --------------------------------------------------
# Load artifacts
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    use_scaler = joblib.load("use_scaler.pkl")

    scaler = None
    if use_scaler:
        scaler = joblib.load("scaler.pkl")

    return model, feature_columns, use_scaler, scaler


model, feature_columns, use_scaler, scaler = load_artifacts()

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("🚖 Taxi Trip Price Prediction")
st.markdown(
    "Predict taxi trip price using a Machine Learning model trained on normalized fare data."
)

st.divider()

# --------------------------------------------------
# User Inputs
# --------------------------------------------------
st.subheader("📥 Enter Trip Details")

col1, col2 = st.columns(2)

with col1:
    distance = st.number_input(
        "Trip Distance (km)",
        min_value=0.1,
        value=5.0,
        help="Dataset range: approx 0–20 km"
    )

    duration = st.number_input(
        "Trip Duration (minutes)",
        min_value=1.0,
        value=15.0
    )

    passengers = st.number_input(
        "Passenger Count",
        min_value=1,
        value=2
    )

    base_fare = st.number_input(
        "Base Fare",
        min_value=0.0,
        value=10.0,
        help="Dataset range: approx 5–20"
    )

with col2:
    per_km = st.number_input(
        "Per Km Rate",
        min_value=0.1,
        value=2.0,
        help="Dataset range: approx 1–3"
    )

    per_min = st.number_input(
        "Per Minute Rate",
        min_value=0.1,
        value=1.0
    )

    time_of_day = st.selectbox(
        "Time of Day",
        ["Morning", "Evening", "Night"]
    )

    day_type = st.selectbox(
        "Day Type",
        ["Weekday", "Weekend"]
    )

traffic = st.selectbox(
    "Traffic Conditions",
    ["Low", "Medium", "High"]
)

weather = st.selectbox(
    "Weather",
    ["Clear", "Rain", "Snow"]
)

# --------------------------------------------------
# Encode categorical inputs
# --------------------------------------------------
input_data = {
    "Trip_Distance_km": distance,
    "Passenger_Count": passengers,
    "Base_Fare": base_fare,
    "Per_Km_Rate": per_km,
    "Per_Minute_Rate": per_min,
    "Trip_Duration_Minutes": duration,

    "Time_of_Day_Evening": 1 if time_of_day == "Evening" else 0,
    "Time_of_Day_Morning": 1 if time_of_day == "Morning" else 0,
    "Time_of_Day_Night": 1 if time_of_day == "Night" else 0,

    "Day_of_Week_Weekend": 1 if day_type == "Weekend" else 0,

    "Traffic_Conditions_Low": 1 if traffic == "Low" else 0,
    "Traffic_Conditions_Medium": 1 if traffic == "Medium" else 0,

    "Weather_Rain": 1 if weather == "Rain" else 0,
    "Weather_Snow": 1 if weather == "Snow" else 0
}

input_df = pd.DataFrame([input_data])
input_df = input_df[feature_columns]

# --------------------------------------------------
# Prediction
# --------------------------------------------------
st.divider()

if st.button("🚀 Predict Trip Price"):
    if scaler is not None:
        input_df = scaler.transform(input_df)

    prediction = model.predict(input_df)[0]

    st.success(f"💰 Estimated Trip Price: **{prediction:.2f}**")

    st.caption(
        "ℹ️ Note: Prices are based on the dataset scale (approx range: 6–116), not real-world currency."
    )

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Machine Learning & Streamlit")
