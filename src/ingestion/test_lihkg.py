import os
from dotenv import load_dotenv
from apify_client import ApifyClient

load_dotenv()

client = ApifyClient(os.getenv("APIFY_API_TOKEN"))

print("Testing LIHKG scraper...")

run = client.actor(
    "claude_code_reviewer/lihkg-scraper-en"
).call(
    run_input={
        "mode": "search",
        "keywords": ["騰訊", "Tencent", "0700"],
        "order": "desc_reply_time",
        "dateFrom": "10d",
        "maxItems": 5
    }
)

items = list(
    client.dataset(run.default_dataset_id).iterate_items()
)

print("\nTotal results:", len(items))

for item in items[:5]:
    print("\nTitle:", item.get("title"))
    print("Content:", item.get("content"))
    print("Replies:", item.get("reply_count"))
    print("URL:", item.get("thread_url"))

print("\nLIHKG test completed!")
