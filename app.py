import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.title("🎬 Movie Sentiment Analyzer")
st.write("Simple RNN Sentiment Prediction")

review = st.text_area("Enter Movie Review")

if st.button("Predict Sentiment"):

    response = requests.post(
        API_URL,
        json={"text": review}
    )

    result = response.json()

    st.success(f"Sentiment: {result['sentiment']}")
    st.write(f"Confidence: {result['confidence']:.2f}")
