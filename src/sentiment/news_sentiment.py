
import pandas as pd
import os
from transformers import pipeline

MODEL_NAME = "tabularisai/multilingual-sentiment-analysis"

print("Loading multilingual sentiment model...")

analyzer = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1,
    top_k=None
)

df = pd.read_csv("data/raw/news_data.csv")

weights = {
    "Very Negative": -1.0,
    "Negative": -0.5,
    "Neutral": 0.0,
    "Positive": 0.5,
    "Very Positive": 1.0
}

def analyze_sentiment(text):

    if pd.isna(text) or not str(text).strip():
        return 0.0, "neutral"

    try:
        predictions = analyzer(
            str(text),
            truncation=True,
            max_length=256
        )[0]

        sentiment_score = sum(
            weights.get(item["label"], 0.0) * item["score"]
            for item in predictions
        )

        predicted_label = max(
            predictions,
            key=lambda item: item["score"]
        )["label"]

        return sentiment_score, predicted_label.lower()

    except Exception as e:
        print("Sentiment error:", e)
        return 0.0, "error"


results = [
    analyze_sentiment(title)
    for title in df["title"]
]

df[["sentiment_score", "sentiment"]] = pd.DataFrame(
    results,
    index=df.index
)

os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/news_sentiment.csv",
    index=False
)

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nAverage sentiment by ticker:")
print(df.groupby("ticker")["sentiment_score"].mean())

print("\nMissing scores:", df["sentiment_score"].isna().sum())

print("\nMultilingual sentiment analysis completed!")
