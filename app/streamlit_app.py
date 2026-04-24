import streamlit as st
import joblib
import os
import numpy as np

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

MODEL_PATH = os.path.join(MODEL_DIR, "genre_classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


# -------------------------------
# Load artifacts
# -------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, vectorizer, label_encoder


model, vectorizer, label_encoder = load_artifacts()


# -------------------------------
# Prediction function
# -------------------------------
def predict_genre(title, description):
    text = title + " " + description
    X = vectorizer.transform([text])

    probs = model.predict_proba(X)[0]

    # Top prediction
    top_idx = np.argmax(probs)
    genre = label_encoder.inverse_transform([top_idx])[0]
    confidence = probs[top_idx]

    # Top 5 predictions
    top_indices = probs.argsort()[-5:][::-1]
    top5 = [(label_encoder.inverse_transform([i])[0], probs[i]) for i in top_indices]

    return genre, confidence, top5


# -------------------------------
# UI
# -------------------------------
st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬")

st.title("🎬 Movie Genre Classifier")

title = st.text_input("Enter Movie Title")
description = st.text_area("Enter Movie Description")

if st.button("Predict Genre"):
    if not description:
        st.warning("Please enter a movie description.")
    else:
        genre, confidence, top5 = predict_genre(title, description)

        st.subheader(f"🎯 Predicted Genre: {genre.title()}")
        st.write(f"Confidence: {confidence*100:.2f}%")

        st.subheader("Top Predictions:")
        for g, c in top5:
            st.write(f"- {g.title()} ({c*100:.2f}%)")

        # Bonus chart
        st.subheader("Confidence Distribution")
        chart_data = {g: float(c) for g, c in top5}
        st.bar_chart(chart_data)
