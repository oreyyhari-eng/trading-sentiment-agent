
import pandas as pd
import os

# Load combined sentiment
sentiment = pd.read_csv(
    "data/processed/combined_sentiment.csv"
)

# Calculate daily average sentiment per ticker
daily_sentiment = (
    sentiment.groupby(["ticker", "date"], as_index=False)
    ["sentiment_score"].mean()
)

# Save daily sentiment
os.makedirs("data/processed", exist_ok=True)

daily_sentiment.to_csv(
    "data/processed/final_daily_sentiment.csv",
    index=False
)

print(daily_sentiment.head(20))
print("\nFinal daily sentiment dataset saved!")

print("\nSentiment records by ticker:")
print(daily_sentiment["ticker"].value_counts())

print("\nDate range:")
print(daily_sentiment["date"].min())
print(daily_sentiment["date"].max())