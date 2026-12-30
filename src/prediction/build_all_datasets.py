import pandas as pd
import os

social = pd.read_csv("data/processed/social_daily.csv")
news = pd.read_csv("data/processed/news_daily.csv")

social_pivot = social.pivot_table(
    index=["ticker", "date"],
    columns="source",
    values="sentiment_score",
    aggfunc="mean"
).reset_index()

count_pivot = social.pivot_table(
    index=["ticker", "date"],
    columns="source",
    values="post_count",
    aggfunc="sum"
).reset_index()

social_pivot.columns.name = None
count_pivot.columns.name = None

data = social_pivot.merge(
    count_pivot, on=["ticker", "date"], suffixes=("_score", "_count")
)

data = data.merge(news, on=["ticker", "date"], how="outer")

for col in ["naver", "lihkg", "naver_score", "lihkg_score"]:
    if col in data.columns:
        data[col] = data[col].fillna(0)

data["news_sentiment"] = data["news_sentiment"].fillna(0)
data["news_count"] = data["news_count"].fillna(0)

os.makedirs("data/processed/final", exist_ok=True)

tickers = [
    "0700.HK", "9988.HK", "3690.HK", "1810.HK", "0941.HK",
    "005930.KS", "000660.KS", "035420.KS", "035720.KS", "005380.KS"
]

for ticker in tickers:
    path = f"data/processed/{ticker}_stock_data.csv"
    if not os.path.exists(path):
        continue

    stock = pd.read_csv(path)
    stock["date"] = pd.to_datetime(stock["Date"]).dt.strftime("%Y-%m-%d")

    sentiment = data[data["ticker"] == ticker].drop(columns=["ticker"])
    merged = stock.merge(sentiment, on="date", how="left")

    merged.to_csv(
        f"data/processed/final/{ticker}_training_data.csv",
        index=False
    )
    print(f"Created dataset: {ticker} ({len(merged)} rows)")

print("All available market datasets created.")
