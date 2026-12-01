
import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬"
)

st.title("🎬 AI Movie Sentiment Analyzer")
st.write("Enter your movie review below.")

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="khadija123it/movie-sentiment-analyzer"
    )

sentiment_model = load_model()

review = st.text_area("Write your movie review:")

if st.button("Analyze Sentiment"):
    if review.strip():
        result = sentiment_model(review)[0]

        label = result["label"]

        if label == "LABEL_1":
            sentiment = "POSITIVE"
        elif label == "LABEL_0":
            sentiment = "NEGATIVE"
        else:
            sentiment = label

        st.subheader("Model Prediction")
        st.write("Sentiment:", sentiment)
        st.write(
            "Confidence:",
            round(result["score"] * 100, 2),
            "%"
        )
    else:
        st.warning("Please enter a review.")
