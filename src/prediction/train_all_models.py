import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

folder = "data/processed/final"
os.makedirs("data/processed/predictions", exist_ok=True)

tickers = [
    "0700.HK", "9988.HK", "3690.HK", "1810.HK", "0941.HK",
    "005930.KS", "000660.KS", "035420.KS", "035720.KS", "005380.KS"
]

results = []

for ticker in tickers:
    path = f"{folder}/{ticker}_training_data.csv"
    if not os.path.exists(path):
        print(f"Skipped {ticker}: dataset unavailable")
        continue

    df = pd.read_csv(path)
    df = df.sort_values("Date").copy()

    if "Close" not in df.columns:
        print(f"Skipped {ticker}: Close column missing")
        continue

    df["return_1d"] = df["Close"].pct_change()
    df["return_5d"] = df["Close"].pct_change(5)
    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_10"] = df["Close"].rolling(10).mean()
    df["volume_change"] = df["Volume"].pct_change().replace(
        [np.inf, -np.inf], np.nan
    )

    sentiment_features = [
        c for c in [
            "news_sentiment", "news_count",
            "naver_score", "naver_count",
            "lihkg_score", "lihkg_count"
        ] if c in df.columns
    ]

    for col in sentiment_features:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    price_features = [
        "Close", "return_1d", "return_5d",
        "ma_5", "ma_10", "Volume", "volume_change"
    ]

    df["target"] = df["Close"].shift(-1)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=price_features + ["target"]).copy()

    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]

    if len(train) < 50 or len(test) < 10:
        print(f"Skipped {ticker}: insufficient data")
        continue

    model_price = RandomForestRegressor(
        n_estimators=150, max_depth=8, random_state=42, n_jobs=-1
    )
    model_full = RandomForestRegressor(
        n_estimators=150, max_depth=8, random_state=42, n_jobs=-1
    )

    model_price.fit(train[price_features], train["target"])
    full_features = price_features + sentiment_features
    model_full.fit(train[full_features], train["target"])

    baseline_pred = test["Close"].values
    price_pred = model_price.predict(test[price_features])
    full_pred = model_full.predict(test[full_features])

    baseline_mae = mean_absolute_error(test["target"], baseline_pred)
    price_mae = mean_absolute_error(test["target"], price_pred)
    full_mae = mean_absolute_error(test["target"], full_pred)

    latest = df.iloc[-1]
    next_prediction = model_full.predict(
        df[full_features].iloc[[-1]]
    )[0]

    results.append({
        "ticker": ticker,
        "test_rows": len(test),
        "baseline_mae": baseline_mae,
        "price_only_mae": price_mae,
        "price_sentiment_mae": full_mae,
        "sentiment_improvement": price_mae - full_mae,
        "price_only_r2": r2_score(test["target"], price_pred),
        "price_sentiment_r2": r2_score(test["target"], full_pred),
        "latest_close": latest["Close"],
        "predicted_next_close": next_prediction
    })

    output = test[["Date", "Close", "target"]].copy()
    output["price_only_prediction"] = price_pred
    output["price_sentiment_prediction"] = full_pred
    output.to_csv(
        f"data/processed/predictions/{ticker}_predictions.csv",
        index=False
    )

    print(
        f"{ticker}: Baseline MAE={baseline_mae:.4f} | "
        f"Price MAE={price_mae:.4f} | "
        f"Price+Sentiment MAE={full_mae:.4f}"
    )

summary = pd.DataFrame(results)
summary.to_csv(
    "data/processed/predictions/model_summary.csv", index=False
)

print("\nMODEL SUMMARY")
print(summary.to_string(index=False))
print("\nSaved results in data/processed/predictions/")
