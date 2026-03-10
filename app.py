import streamlit as st
import pickle
import numpy as np

# Load saved model and encoders
model = pickle.load(open("model.pkl", "rb"))
mood_encoder = pickle.load(open("mood_encoder.pkl", "rb"))
aesthetic_encoder = pickle.load(open("aesthetic_encoder.pkl", "rb"))

# Title
st.title("👗 Aesthetic Outfit Forecaster")

st.write("Predict clothing aesthetic based on weather and mood")

# Sidebar inputs
st.sidebar.header("User Input")

# Temperature slider (using age as proxy)
temperature = st.sidebar.slider(
    "Temperature (Cold → Hot)",
    min_value=0,
    max_value=100,
    value=25
)

# Mood dropdown (using class_name)
mood = st.sidebar.selectbox(
    "Select Mood / Style",
    mood_encoder.classes_
)

# Encode mood
mood_encoded = mood_encoder.transform([mood])[0]

# Prediction button
if st.sidebar.button("Predict Outfit"):

    input_data = np.array([[temperature, mood_encoded]])

    prediction = model.predict(input_data)

    result = aesthetic_encoder.inverse_transform(prediction)[0]

    st.subheader("Recommended Outfit Aesthetic")

    st.success(result)

    # Optional aesthetic images
    if result.lower() == "dresses":
        st.image("https://i.imgur.com/8zQZ6Fq.jpg")

    elif result.lower() == "tops":
        st.image("https://i.imgur.com/7pG6F9B.jpg")

    elif result.lower() == "bottoms":
        st.image("https://i.imgur.com/l9Q8P8h.jpg")

    elif result.lower() == "jackets":
        st.image("https://i.imgur.com/8U4M9yF.jpg")