
import os
import pandas as pd
from dotenv import load_dotenv
from exa_py import Exa
from datetime import datetime, timedelta, timezone

load_dotenv()

exa = Exa(api_key=os.getenv("EXA_API_KEY"))

assets = {
    # Hong Kong
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0941.HK": "China Mobile",

    # South Korea
    "005930.KS": "Samsung Electronics",
    "000660.KS": "SK Hynix",
    "035420.KS": "NAVER",
    "035720.KS": "Kakao",
    "005380.KS": "Hyundai Motor",

    # Existing prototype assets
    "AAPL": "Apple",
    "MSFT": "Microsoft"
}

all_news = []

cutoff_date = (
    datetime.now(timezone.utc) - timedelta(days=730)
).strftime("%Y-%m-%d")

for ticker, company in assets.items():

    queries = [
        f"{company} stock earnings financial results",
        f"{company} stock price market analysis",
        f"{company} business financial news",
        f"{company} investor outlook stock forecast"
    ]

    for query in queries:

        print(f"\nSearching {ticker}: {query}")

        try:
            results = exa.search(
                query,
                num_results=50,
                start_published_date=cutoff_date,
                type="auto"
            )

            for result in results.results:
                all_news.append({
                    "ticker": ticker,
                    "company": company,
                    "title": result.title,
                    "url": result.url,
                    "published_date": result.published_date
                })

        except Exception as e:
            print(f"Error searching {ticker}: {e}")

df = pd.DataFrame(all_news)

if not df.empty:
    df = df.drop_duplicates(subset=["ticker", "url"])

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/news_data.csv", index=False)

    print("\nTotal unique articles:", len(df))
    print("\nArticles per ticker:")
    print(df["ticker"].value_counts())

    print("\nDate coverage:")
    print(
        df.groupby("ticker")["published_date"]
        .agg(["min", "max", "count"])
    )
else:
    print("No news articles collected.")

print("\nNews collection completed!")
