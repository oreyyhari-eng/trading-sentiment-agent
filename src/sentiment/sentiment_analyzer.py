
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import os

analyzer = SentimentIntensityAnalyzer()

# Sample posts for testing our pipeline
posts = [
    {"ticker": "AAPL", "date": "2026-12-26", "text": "Apple stock is performing amazingly!"},
    {"ticker": "AAPL", "date": "2026-12-27", "text": "Apple sales are growing strongly."},
    {"ticker": "AAPL", "date": "2026-12-28", "text": "Apple is facing serious market challenges."},
    {"ticker": "MSFT", "date": "2026-12-26", "text": "Microsoft is showing strong growth."},
    {"ticker": "MSFT", "date": "2026-12-27", "text": "Microsoft stock looks promising."},
    {"ticker": "MSFT", "date": "2026-12-28", "text": "Microsoft faces weak demand."}
]

results = []

for post in posts:
    scores = analyzer.polarity_scores(post["text"])
    results.append({
        "ticker": post["ticker"],
        "date": post["date"],
        "text": post["text"],
        "sentiment_score": scores["compound"]
    })

df = pd.DataFrame(results)

# Save daily average sentiment for each ticker
daily_sentiment = (
    df.groupby(["ticker", "date"], as_index=False)
    ["sentiment_score"].mean()
)

os.makedirs("data/processed", exist_ok=True)

daily_sentiment.to_csv(
    "data/processed/daily_sentiment.csv",
    index=False
)

print(daily_sentiment)
print("\nDaily sentiment data saved successfully!")
