
import os
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient

load_dotenv()

token = os.getenv("APIFY_API_TOKEN")

if not token:
    raise ValueError("APIFY_API_TOKEN missing from .env")

client = ApifyClient(token)

print("Starting Naver scraper...")

run = client.actor(
    "hgservices/naver-stock-discussion-scraper"
).call(
    run_input={
        "stocks": ["005930"],
        "dateFrom": "2026-12-20",
        "maxResults": 20
    }
)

if not run:
    raise RuntimeError("Apify actor did not return a run.")

items = list(
    client.dataset(run.default_dataset_id).iterate_items()
)

posts = [
    item for item in items
    if item.get("type") == "post"
]

os.makedirs("data/raw", exist_ok=True)

if posts:
    df = pd.DataFrame(posts)
    df.to_csv(
        "data/raw/naver_samsung_test.csv",
        index=False
    )

    print("\nPosts collected:", len(posts))
    print("\nSample posts:")
    print(
        df[["title", "text", "writtenAt", "views", "likes"]]
        .head(5)
        .to_string(index=False)
    )
else:
    print("No posts returned.")
    print("Actor output:", items)

print("\nNaver test completed!")
