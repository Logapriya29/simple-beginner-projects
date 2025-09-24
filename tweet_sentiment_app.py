# --------------------------------------
# Tweet Sentiment Analysis Dashboard
# --------------------------------------
# Run with: streamlit run tweet_sentiment_app.py
# --------------------------------------

import pandas as pd
import re
import nltk
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# NLTK stopwords
nltk.download("stopwords")
from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words("english"))

# ----------------------------
# Helper functions
# ----------------------------
def clean_tweet(text):
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)   # remove mentions
    text = re.sub(r"#", "", text)                # remove hashtags
    text = re.sub(r"http\S+", "", text)          # remove links
    text = re.sub(r"[^a-zA-Z\s]", "", text)      # remove special chars
    text = text.lower().strip()
    text = " ".join([word for word in text.split() if word not in STOPWORDS])
    return text

# ----------------------------
# Load dataset
# ----------------------------
df = pd.read_csv("tweets.csv")  # must have columns: ['tweet','sentiment']
df["clean_tweet"] = df["tweet"].astype(str).apply(clean_tweet)

# ----------------------------
# Train model
# ----------------------------
X = df["clean_tweet"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("📊 Tweet Sentiment Analysis Dashboard")

# Input box
user_input = st.text_area("Enter a tweet to analyze:", "I love Python!")

if st.button("Analyze Sentiment"):
    cleaned = clean_tweet(user_input)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    st.subheader(f"🔍 Predicted Sentiment: **{prediction.capitalize()}**")

# ----------------------------
# Show dataset distribution
# ----------------------------
st.subheader("📈 Sentiment Distribution in Dataset")
sent_counts = df["sentiment"].value_counts()

fig, ax = plt.subplots()
sent_counts.plot(kind="bar", color=["green", "red", "gray"], ax=ax)
plt.title("Sentiment Count in Dataset")
plt.xlabel("Sentiment")
plt.ylabel("Count")
st.pyplot(fig)
