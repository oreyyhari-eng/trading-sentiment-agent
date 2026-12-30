import pandas as pd
import os

naver = pd.read_csv("data/processed/naver_sentiment.csv")
lihkg = pd.read_csv("data/processed/lihkg_sentiment.csv")
news = pd.read_csv("data/processed/news_sentiment.csv")

social = pd.concat([
    naver[["ticker", "writtenAt", "sentiment_score"]].assign(source="naver"),
    lihkg[["ticker", "created_at", "sentiment_score"]]
        .rename(columns={"created_at": "writtenAt"})
        .assign(source="lihkg")
], ignore_index=True)

social["writtenAt"] = pd.to_datetime(social["writtenAt"], utc=True)
social["date"] = social["writtenAt"].dt.strftime("%Y-%m-%d")

news["date"] = pd.to_datetime(
    news["published_date"], utc=True, errors="coerce"
).dt.strftime("%Y-%m-%d")

news = news.dropna(subset=["date"])

social_daily = social.groupby(
    ["ticker", "date", "source"]
).agg(
    sentiment_score=("sentiment_score", "mean"),
    post_count=("sentiment_score", "size")
).reset_index()

news_daily = news.groupby(
    ["ticker", "date"]
).agg(
    news_sentiment=("sentiment_score", "mean"),
    news_count=("sentiment_score", "size")
).reset_index()

social_daily.to_csv("data/processed/social_daily.csv", index=False)
news_daily.to_csv("data/processed/news_daily.csv", index=False)

print("Social records:", len(social_daily))
print("News records:", len(news_daily))
print("Social stocks:", sorted(social["ticker"].unique()))
print("Saved combined daily source datasets.")
