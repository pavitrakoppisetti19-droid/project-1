import streamlit as st
import pickle
import numpy as np

# Load trained model and encoders
model = pickle.load(open("model.pkl", "rb"))
mood_encoder = pickle.load(open("mood_encoder.pkl", "rb"))
aesthetic_encoder = pickle.load(open("aesthetic_encoder.pkl", "rb"))

# App Title
st.title("👗 Aesthetic Outfit Forecaster")

st.write("Predict clothing aesthetic based on weather and mood")

# Sidebar Inputs
st.sidebar.header("User Input")

# Temperature Slider
temperature = st.sidebar.slider(
    "Temperature (Cold → Hot)",
    min_value=0,
    max_value=100,
    value=25
)

# Mood Dropdown
mood = st.sidebar.selectbox(
    "Select Mood / Style",
    mood_encoder.classes_
)

# Encode mood
mood_encoded = mood_encoder.transform([mood])[0]

# Prediction Button
if st.sidebar.button("Predict Outfit"):

    # Prepare input
    input_data = np.array([[temperature, mood_encoded]])

    # Model prediction
    prediction = model.predict(input_data)

    # Decode prediction
    result = aesthetic_encoder.inverse_transform(prediction)[0]

    # Display Result
    st.subheader("Recommended Outfit Aesthetic")
    st.success(result)

    # Outfit Images
    if result.lower() == "dresses":
        st.image(
            "https://images.unsplash.com/photo-1515372039744-b8f02a3ae446",
            caption="Recommended Style: Dresses",
            width=400
        )

    elif result.lower() == "tops":
        st.image(
            "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab",
            caption="Recommended Style: Tops",
            width=400
        )

    elif result.lower() == "bottoms":
        st.image(
            "https://images.unsplash.com/photo-1593030761757-71fae45fa0e7",
            caption="Recommended Style: Bottoms",
            width=400
        )

    elif result.lower() == "jackets":
        st.image(
            "https://images.unsplash.com/photo-1542060748-10c28b62716f",
            caption="Recommended Style: Jackets",
            width=400
        )
