import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="HK & Korea Market Sentiment Agent",
    page_icon="📈",
    layout="wide"
)

st.title("📈 HK & South Korea Sentiment Price Prediction Agent")
st.caption("Market prices, public social sentiment, news sentiment and next-day predictions")

summary_path = "data/processed/predictions/model_summary.csv"

if not os.path.exists(summary_path):
    st.error("Model results not found. Run the training script first.")
    st.stop()

summary = pd.read_csv(summary_path)

names = {
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0941.HK": "China Mobile",
    "005930.KS": "Samsung Electronics",
    "000660.KS": "SK Hynix",
    "035420.KS": "NAVER",
    "035720.KS": "Kakao",
    "005380.KS": "Hyundai Motor"
}

summary["company"] = summary["ticker"].map(names).fillna(summary["ticker"])
summary["market"] = summary["ticker"].apply(
    lambda x: "Hong Kong" if x.endswith(".HK") else "South Korea"
)
summary["direction"] = summary.apply(
    lambda r: "UP" if r["predicted_next_close"] > r["latest_close"] else "DOWN",
    axis=1
)
summary["predicted_change_pct"] = (
    (summary["predicted_next_close"] - summary["latest_close"])
    / summary["latest_close"] * 100
)

st.subheader("Market overview")

c1, c2, c3 = st.columns(3)
c1.metric("Stocks evaluated", len(summary))
c2.metric("Hong Kong stocks", (summary["market"] == "Hong Kong").sum())
c3.metric("South Korean stocks", (summary["market"] == "South Korea").sum())

st.subheader("Next-day prediction ranking")
display = summary.sort_values("predicted_change_pct", ascending=False)

st.dataframe(
    display[[
        "company", "ticker", "market", "latest_close",
        "predicted_next_close", "predicted_change_pct", "direction"
    ]].rename(columns={
        "company": "Company",
        "ticker": "Ticker",
        "market": "Market",
        "latest_close": "Latest close",
        "predicted_next_close": "Predicted next close",
        "predicted_change_pct": "Predicted change (%)",
        "direction": "Direction"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("Prediction comparison")
fig = px.bar(
    display,
    x="company",
    y="predicted_change_pct",
    color="market",
    title="Model-predicted next-session percentage change",
    labels={
        "company": "Company",
        "predicted_change_pct": "Predicted change (%)",
        "market": "Market"
    }
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Model evaluation")
st.caption(
    "Chronological 80/20 holdout. Positive sentiment improvement means "
    "price-plus-sentiment had lower MAE than the price-only model."
)

st.dataframe(
    summary[[
        "company", "baseline_mae", "price_only_mae",
        "price_sentiment_mae", "sentiment_improvement",
        "price_sentiment_r2"
    ]].rename(columns={
        "company": "Company",
        "baseline_mae": "Previous-close baseline MAE",
        "price_only_mae": "Price-only MAE",
        "price_sentiment_mae": "Price + sentiment MAE",
        "sentiment_improvement": "Sentiment improvement",
        "price_sentiment_r2": "Price + sentiment R²"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("Individual stock analysis")
selected = st.selectbox(
    "Select a stock",
    summary["ticker"].tolist(),
    format_func=lambda x: f"{names.get(x, x)} ({x})"
)

row = summary[summary["ticker"] == selected].iloc[0]

a, b, c = st.columns(3)
a.metric("Latest close", f"{row['latest_close']:,.2f}")
b.metric("Predicted next close", f"{row['predicted_next_close']:,.2f}")
c.metric("Predicted change", f"{row['predicted_change_pct']:.2f}%")

prediction_path = f"data/processed/predictions/{selected}_predictions.csv"
if os.path.exists(prediction_path):
    pred = pd.read_csv(prediction_path)
    fig = px.line(
        pred,
        x="Date",
        y=["target", "price_only_prediction", "price_sentiment_prediction"],
        title=f"{names.get(selected, selected)}: Actual vs predicted test prices",
        labels={"value": "Price", "Date": "Date", "variable": "Series"}
    )
    st.plotly_chart(fig, use_container_width=True)

stock_path = f"data/processed/final/{selected}_training_data.csv"
if os.path.exists(stock_path):
    stock = pd.read_csv(stock_path)
    if "Close" in stock.columns:
        fig = px.line(
            stock,
            x="Date",
            y="Close",
            title=f"{names.get(selected, selected)} historical closing price"
        )
        st.plotly_chart(fig, use_container_width=True)

st.info(
    "Research prototype only. Predictions are experimental, not investment advice. "
    "Sentiment coverage varies by stock and source."
)

st.caption("Data sources: Yahoo Finance, Exa news search, Naver Finance and LIHKG.")
