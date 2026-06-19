import streamlit as st
import re
import nltk
import pickle
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER
nltk.download('vader_lexicon')

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🧠",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# ---------------- CLEANING ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# ---------------- SENTIMENT ----------------
sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = sia.polarity_scores(text)
    compound = score['compound']

    if compound >= 0.05:
        return "Positive 🙂"
    elif compound <= -0.05:
        return "Negative 😡"
    else:
        return "Neutral 😐"

# ---------------- EXPLAINABLE AI ----------------
suspicious_words = [
    "amazing", "buy now", "best", "perfect",
    "incredible", "must buy", "awesome",
    "great deal", "highly recommend"
]

def explain_review(text):
    text = text.lower()
    found = []

    for word in suspicious_words:
        if word in text:
            found.append(word)

    return found

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1e1e2f, #121212);
    color: white;
}

.stApp {
    background: linear-gradient(135deg, #1e1e2f, #121212);
}

.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    background: linear-gradient(90deg, #00dbde, #fc00ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    margin-bottom: 20px;
    color: #ccc;
}

.card {
    background: rgba(255, 255, 255, 0.05);
    padding: 20px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
    box-shadow: 0px 4px 20px rgba(0,0,0,0.4);
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- UI ----------------

st.markdown('<div class="title">🧠 Fake Review Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered fake review analyzer 🚀</div>', unsafe_allow_html=True)

review = st.text_area("✍️ Enter Product Review", height=150)

if st.button("🔍 Analyze Review"):

    if review.strip() == "":
        st.warning("⚠️ Please enter a review")
    else:
        clean = clean_text(review)
        vector = vectorizer.transform([clean])

        prediction = model.predict(vector)
        prob = model.predict_proba(vector)

        confidence = max(prob[0]) * 100
        sentiment = get_sentiment(review)
        reasons = explain_review(review)

        st.markdown('<div class="card">', unsafe_allow_html=True)

        # Result
        if prediction[0] == 1:
            st.error("❌ Fake Review Detected")
        else:
            st.success("✅ Genuine Review")

        # Confidence
        st.write(f"### 🔥 Confidence: {confidence:.2f}%")
        st.progress(int(confidence))

        # Sentiment
        st.write(f"### 💬 Sentiment: {sentiment}")

        # Explanation
        if reasons:
            st.write("### ⚠️ Suspicious Words:")
            for word in reasons:
                st.write(f"• {word}")
        else:
            st.write("### ✅ No suspicious words")

        st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div style='text-align:center; margin-top:30px; color:gray;'>
🚀 Developed by <b>Utsav Jha</b>
</div>
""", unsafe_allow_html=True)