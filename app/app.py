import streamlit as st
import pickle
import re

# -----------------------------
# Load Model and Vectorizer
# -----------------------------
import os
import pickle

BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, "fake_news_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

# -----------------------------
# Text Cleaning (same as training)
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# -----------------------------
# Prediction Function
# -----------------------------
def predict_news(news):
    news = clean_text(news)
    vector = vectorizer.transform([news])
    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]
    confidence = max(probability) * 100
    return prediction, confidence

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Fake News Detection")

st.write("Enter a news headline or article to check if it is real or fake.")

st.markdown("### Example Inputs")

st.code("The government announced a new economic policy today.")
st.code("Scientists discovered a pill that makes humans live for 300 years.")

news_input = st.text_area("Enter News Article")

if st.button("Check News"):

    if news_input.strip() == "":
        st.warning("Please enter some news text")

    else:

        prediction, confidence = predict_news(news_input)

        if prediction == 1:

            st.success("Prediction: REAL NEWS")

        else:

            st.error("Prediction: FAKE NEWS")

        st.write(f"Confidence: {confidence:.2f}%")
        st.progress(int(confidence))