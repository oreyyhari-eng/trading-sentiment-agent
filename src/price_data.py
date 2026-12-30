
import yfinance as yf
import pandas as pd
import os

assets = {
    # Hong Kong stocks
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0941.HK": "China Mobile",

    # South Korean stocks
    "005930.KS": "Samsung Electronics",
    "000660.KS": "SK Hynix",
    "035420.KS": "NAVER",
    "035720.KS": "Kakao",
    "005380.KS": "Hyundai Motor",

    # Existing US stocks
    "AAPL": "Apple",
    "MSFT": "Microsoft"
}

os.makedirs("data/processed", exist_ok=True)

for ticker, company in assets.items():

    print(f"\nDownloading {company} ({ticker})...")

    stock = yf.Ticker(ticker)
    data = stock.history(period="2y", interval="1d")

    if not data.empty:
        data.to_csv(
            f"data/processed/{ticker}_stock_data.csv"
        )
        print(f"Saved {len(data)} records!")
    else:
        print(f"No data found for {ticker}")

print("\nPrice collection completed!")
