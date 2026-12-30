
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load MSFT dataset
df = pd.read_csv(
    "data/processed/MSFT_final_training_data.csv"
)

# Predict next trading day's closing price
y = df["Close"].shift(-1)

# Model 1: Price-only features
price_features = ["Close", "Volume"]

# Model 2: Price + sentiment features
sentiment_features = [
    "Close",
    "Volume",
    "sentiment_score",
    "news_count",
    "social_count",
    "news_sentiment",
    "social_sentiment",
    "has_sentiment"
]

# Prepare datasets
y = y.iloc[:-1]

X_price = df[price_features].iloc[:-1]
X_sentiment = df[sentiment_features].iloc[:-1].fillna(0)

# Chronological 80/20 split
split = int(len(y) * 0.8)

X_price_train = X_price.iloc[:split]
X_price_test = X_price.iloc[split:]

X_sentiment_train = X_sentiment.iloc[:split]
X_sentiment_test = X_sentiment.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train price-only model
price_model = LinearRegression()
price_model.fit(X_price_train, y_train)

price_predictions = price_model.predict(X_price_test)

# Train price + sentiment model
sentiment_model = LinearRegression()
sentiment_model.fit(X_sentiment_train, y_train)

sentiment_predictions = sentiment_model.predict(X_sentiment_test)

# Evaluate models
price_mae = mean_absolute_error(y_test, price_predictions)
sentiment_mae = mean_absolute_error(y_test, sentiment_predictions)

price_r2 = r2_score(y_test, price_predictions)
sentiment_r2 = r2_score(y_test, sentiment_predictions)

# Baseline: tomorrow = today's closing price
baseline_mae = mean_absolute_error(
    y_test,
    X_price_test["Close"]
)

print("\n===== MODEL COMPARISON =====")

print("Baseline MAE:", baseline_mae)

print("\nPrice-only model:")
print("MAE:", price_mae)
print("R2:", price_r2)

print("\nPrice + sentiment model:")
print("MAE:", sentiment_mae)
print("R2:", sentiment_r2)

print("\nSentiment improvement in MAE:", price_mae - sentiment_mae)
