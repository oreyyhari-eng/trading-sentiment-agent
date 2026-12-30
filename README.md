# HengSeng Sentiment Price Prediction Agent

## Project Overview

This project is a sentiment-based stock price prediction prototype covering five Hong Kong stocks and five South Korean stocks. It combines historical stock prices, financial news, and social discussion data to analyze sentiment and predict the next-session stock price.

## Features

- Historical stock price collection for 10 stocks.
- Financial news collection using Exa API.
- Social discussion collection using Apify.
- Multilingual sentiment analysis.
- Next-session price prediction using Random Forest.
- Comparison of baseline, price-only, and price-plus-sentiment models.
- Streamlit dashboard for visualizing predictions and model performance.

## Data Sources

**Financial News**
- Exa API

**Social Data**
- Naver Finance: `hgservices/naver-stock-discussion-scraper`
- LIHKG: `claude_code_reviewer/lihkg-scraper-en`

## Stocks Covered

**Hong Kong**
- Tencent (0700.HK)
- Alibaba (9988.HK)
- Meituan (3690.HK)
- Xiaomi (1810.HK)
- China Mobile (0941.HK)

**South Korea**
- Samsung Electronics (005930.KS)
- SK Hynix (000660.KS)
- NAVER (035420.KS)
- Kakao (035720.KS)
- Hyundai Motor (005380.KS)

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- VADER / multilingual sentiment analysis
- Exa API
- Apify
- Streamlit
- yfinance

## Setup

Clone the repository:

```bash
git clone https://github.com/oreyyhari-eng/trading-sentiment-agent.git
cd trading-sentiment-agent
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file using `.env.example` and add your own API credentials.

Run the dashboard:

```bash
streamlit run app.py
```

## Model Evaluation

The project uses a chronological 80/20 train-test split and compares:
- Previous-price baseline
- Price-only Random Forest
- Price-plus-sentiment Random Forest

Sentiment improved test MAE for 6 of the 10 stocks and worsened it for 4. The results therefore do not establish a consistent predictive benefit from sentiment.

## Limitations

- LIHKG collection produced only 8 threads across 3 Hong Kong stocks.
- A second reliable Hong Kong social source could not be collected.
- Social data coverage is limited.
- Walk-forward validation has not yet been performed.
- Timestamp alignment and further out-of-sample testing need improvement.

This project is a research prototype, not a production-ready trading system.