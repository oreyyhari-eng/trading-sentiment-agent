import os
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient
from transformers import pipeline

load_dotenv()
client = ApifyClient(os.getenv("APIFY_API_TOKEN"))

stocks = {
    "0700.HK": ["騰訊", "Tencent", "0700"],
    "9988.HK": ["阿里巴巴", "Alibaba", "9988"],
    "3690.HK": ["美團", "Meituan", "3690"],
    "1810.HK": ["小米", "Xiaomi", "1810"],
    "0941.HK": ["中國移動", "China Mobile", "0941"]
}

all_posts = []

for ticker, keywords in stocks.items():
    print(f"\nCollecting {ticker}...")

    run = client.actor(
        "claude_code_reviewer/lihkg-scraper-en"
    ).call(run_input={
        "mode": "search",
        "keywords": keywords,
        "order": "desc_reply_time",
        "dateFrom": "10d",
        "maxItems": 100
    })

    items = list(
        client.dataset(run.default_dataset_id).iterate_items()
    )

    for item in items:
        item["ticker"] = ticker
        item["source"] = "lihkg"
        item["sentiment_text"] = (
            item.get("content")
            or item.get("own_text")
            or item.get("title")
            or ""
        )

        if item["sentiment_text"].strip():
            all_posts.append(item)

    print(f"Collected {len(items)} threads")

df = pd.DataFrame(all_posts)

if df.empty:
    raise RuntimeError("No LIHKG posts collected.")

df = df.drop_duplicates(subset=["ticker", "thread_id"])
df["created_at"] = pd.to_datetime(df["created_at"], utc=True)

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

df.to_csv("data/raw/lihkg_posts.csv", index=False)

print("\nLoading multilingual sentiment model...")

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

scores, labels = [], []
texts = df["sentiment_text"].tolist()

for start in range(0, len(texts), 16):
    results = model(
        texts[start:start + 16],
        truncation=True,
        max_length=256
    )

    for result in results:
        probs = {x["label"]: x["score"] for x in result}
        scores.append(sum(weights[k] * probs.get(k, 0) for k in weights))
        labels.append(max(probs, key=probs.get))

df["sentiment_score"] = scores
df["sentiment_label"] = labels

df.to_csv("data/processed/lihkg_sentiment.csv", index=False)

print("\nLIHKG collection and analysis completed!")
print("Total threads:", len(df))
print("\nPosts per stock:")
print(df.groupby("ticker").size())
print("\nAverage sentiment:")
print(df.groupby("ticker")["sentiment_score"].mean())
print("\nSaved data/processed/lihkg_sentiment.csv")
