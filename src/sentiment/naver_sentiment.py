import os
import pandas as pd
from transformers import pipeline

INPUT = "data/raw/naver_posts.csv"
OUTPUT = "data/processed/naver_sentiment.csv"

print("Loading Naver posts...")
df = pd.read_csv(INPUT)

df["content"] = (
    df["title"].fillna("") + ". " + df["text"].fillna("")
).str.strip()

df = df[df["content"].str.len() > 5].copy()

print("Loading multilingual sentiment model...")

model = pipeline(
    "text-classification",
    model="tabularisai/multilingual-sentiment-analysis",
    device=-1,
    top_k=None
)

weights = {
    "Very Negative": -1.0,
    "Negative": -0.5,
    "Neutral": 0.0,
    "Positive": 0.5,
    "Very Positive": 1.0
}

scores = []
labels = []

texts = df["content"].tolist()

for start in range(0, len(texts), 16):
    batch = texts[start:start + 16]
    results = model(batch, truncation=True, max_length=256)

    for result in results:
        probabilities = {
            item["label"]: item["score"] for item in result
        }
        score = sum(
            weights[label] * probabilities.get(label, 0)
            for label in weights
        )
        scores.append(score)
        labels.append(max(probabilities, key=probabilities.get))

df["sentiment_score"] = scores
df["sentiment_label"] = labels
df["writtenAt"] = pd.to_datetime(df["writtenAt"], utc=True)

os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nSentiment analysis completed!")
print("Posts analysed:", len(df))
print("\nSentiment distribution:")
print(df["sentiment_label"].value_counts())
print("\nAverage sentiment by stock:")
print(df.groupby("ticker")["sentiment_score"].mean())
print("\nSaved:", OUTPUT)
