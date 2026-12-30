
import pandas as pd
import os

# Load social sentiment
social = pd.read_csv("data/processed/daily_sentiment.csv")

# Load news sentiment
news = pd.read_csv("data/processed/news_sentiment.csv")

# Prepare social data
social_data = social.copy()
social_data["source"] = "Social"

# Prepare news data
news_data = news.copy()

news_data["date"] = pd.to_datetime(
    news_data["published_date"], utc=True
).dt.strftime("%Y-%m-%d")

news_data["source"] = "News"

news_data = news_data[
    ["ticker", "date", "sentiment_score", "source"]
]

# Combine both sources
combined = pd.concat(
    [social_data, news_data],
    ignore_index=True
)

# Save combined data
os.makedirs("data/processed", exist_ok=True)

combined.to_csv(
    "data/processed/combined_sentiment.csv",
    index=False
)

print(combined)
print("\nCombined sentiment saved successfully!")
