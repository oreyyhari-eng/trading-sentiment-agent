import os
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient

load_dotenv()

token = os.getenv("APIFY_API_TOKEN")
if not token:
    raise ValueError("APIFY_API_TOKEN missing from .env")

client = ApifyClient(token)

stocks = {
    "005930": "005930.KS",
    "000660": "000660.KS",
    "035420": "035420.KS",
    "035720": "035720.KS",
    "005380": "005380.KS",
}

print("Starting Naver Finance collection...")

run = client.actor(
    "hgservices/naver-stock-discussion-scraper"
).call(
    run_input={
        "stocks": list(stocks.keys()),
        "dateFrom": "2026-12-20",
        "maxResults": 100
    }
)

if not run:
    raise RuntimeError("Apify scraper failed.")

items = list(
    client.dataset(run.default_dataset_id).iterate_items()
)

posts = []

for item in items:
    if item.get("type") != "post":
        continue

    code = str(item.get("stockCode", "")).zfill(6)

    if code not in stocks:
        continue

    item["ticker"] = stocks[code]
    item["source"] = "naver_finance"
    posts.append(item)

if not posts:
    raise RuntimeError("No posts collected. Check the Apify run.")

df = pd.DataFrame(posts)

df["writtenAt"] = pd.to_datetime(
    df["writtenAt"], utc=True, errors="coerce"
)

df = df.dropna(subset=["writtenAt", "text"])
df = df.drop_duplicates(
    subset=["ticker", "postId"]
)

os.makedirs("data/raw", exist_ok=True)

df.to_csv("data/raw/naver_posts.csv", index=False)

print("\nCollection completed!")
print("Total posts:", len(df))
print("\nPosts per stock:")
print(df.groupby(["ticker"]).size())
print("\nSaved: data/raw/naver_posts.csv")
