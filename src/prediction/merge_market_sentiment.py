
import pandas as pd
import os

sentiment = pd.read_csv(
    "data/processed/combined_sentiment.csv"
)

# Calculate daily sentiment features
daily_features = (
    sentiment.groupby(["ticker", "date"])
    .apply(
        lambda group: pd.Series({
            "sentiment_score": group["sentiment_score"].mean(),
            "news_count": (group["source"] == "News").sum(),
            "social_count": (group["source"] == "Social").sum(),
            "news_sentiment": group.loc[
                group["source"] == "News",
                "sentiment_score"
            ].mean(),
            "social_sentiment": group.loc[
                group["source"] == "Social",
                "sentiment_score"
            ].mean()
        }),
        include_groups=False
    )
    .reset_index()
)

tickers = daily_features["ticker"].unique()

for ticker in tickers:

    price_file = f"data/processed/{ticker}_stock_data.csv"

    if not os.path.exists(price_file):
        print(f"Price data missing for {ticker}")
        continue

    stock = pd.read_csv(price_file)

    stock["date"] = pd.to_datetime(
        stock["Date"], utc=True
    ).dt.strftime("%Y-%m-%d")

    ticker_features = daily_features[
        daily_features["ticker"] == ticker
    ].drop(columns=["ticker"])

    merged = pd.merge(
        stock,
        ticker_features,
        on="date",
        how="left"
    )

    # Identify whether sentiment was actually observed
    merged["has_sentiment"] = (
        merged["sentiment_score"].notna().astype(int)
    )

    # Keep missing sentiment as NaN, not neutral zero

    merged.to_csv(
        f"data/processed/{ticker}_final_training_data.csv",
        index=False
    )

    print(f"\n{ticker} merged successfully!")

    print(
        merged[
            ["date", "Close", "sentiment_score",
             "news_count", "social_count", "has_sentiment"]
        ].tail(10)
    )

print("\nMarket and sentiment merging completed!")
