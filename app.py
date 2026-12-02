import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="CampusPulse AI",
    page_icon="📊",
    layout="wide"
)

# Load trained model
with open("campus_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
model_columns = saved_data["columns"]

# Load dataset
df = pd.read_csv("campus_data.csv")

# Header
st.title("CampusPulse AI")
st.subheader("Intelligent Campus Crowd Prediction")

st.write(
    "Predict campus crowd levels using machine learning "
    "and explore patterns in campus activity."
)

st.divider()

# Sidebar inputs
st.sidebar.header("Prediction Settings")

locations = sorted(df["location"].unique())

location = st.sidebar.selectbox(
    "Campus Location",
    locations
)

days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

day = st.sidebar.selectbox("Day", days)

hour = st.sidebar.slider(
    "Hour of Day", 8, 22, 12
)

temperature = st.sidebar.slider(
    "Temperature (°C)", 10, 45, 28
)

weather = st.sidebar.selectbox(
    "Weather", ["Sunny", "Cloudy", "Rainy"]
)

exam_week = st.sidebar.selectbox(
    "Exam Week?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

event = st.sidebar.selectbox(
    "Special Event?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Prepare prediction input
input_data = pd.DataFrame([{
    "location": location,
    "day_of_week": day,
    "hour": hour,
    "temperature": temperature,
    "weather": weather,
    "exam_week": exam_week,
    "event": event
}])

input_data = pd.get_dummies(input_data)

input_data = input_data.reindex(
    columns=model_columns,
    fill_value=0
)

# Make prediction
prediction = model.predict(input_data)[0]

probabilities = model.predict_proba(input_data)[0]

confidence = max(probabilities) * 100

# Crowd prediction
st.header("Crowd Prediction")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Predicted Crowd Level",
        prediction
    )

with col2:
    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

# Class probabilities
st.subheader("Class Probabilities")

probability_data = pd.DataFrame({
    "Crowd Level": model.classes_,
    "Probability (%)": probabilities * 100
})

st.bar_chart(
    probability_data.set_index("Crowd Level")
)

st.caption(
    "Predictions are based on a machine learning model "
    "trained using simulated campus data."
)

st.divider()

# Campus activity analytics
st.header("Campus Activity Analytics")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Average Crowd by Location")

    location_data = (
        df.groupby("location")["student_count"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(location_data)

with col2:
    st.subheader("Average Crowd by Hour")

    hourly_data = (
        df.groupby("hour")["student_count"]
        .mean()
        .sort_index()
    )

    st.line_chart(hourly_data)

st.divider()

# Peak hours analysis
st.header("Peak Hours Analysis")

peak_hours = (
    df.groupby(["location", "hour"])["student_count"]
    .mean()
    .reset_index()
)

peak_hours = peak_hours.loc[
    peak_hours.groupby("location")["student_count"].idxmax()
]

peak_hours = peak_hours.sort_values("location")

st.dataframe(
    peak_hours.rename(columns={
        "location": "Location",
        "hour": "Busiest Hour",
        "student_count": "Average Students"
    }),
    use_container_width=True
)

st.divider()

# Crowd level distribution
st.header("Crowd Level Distribution")

crowd_distribution = df["crowd_level"].value_counts()

st.bar_chart(crowd_distribution)

st.divider()

# Dataset preview
st.header("Dataset Explorer")

with st.expander("Explore Dataset"):
    st.dataframe(
        df,
        use_container_width=True
    )

st.success("CampusPulse AI dashboard loaded successfully!")