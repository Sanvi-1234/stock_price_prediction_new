import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load combined dataset
df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

# Clean column names
df.columns = (
    df.columns.str.replace("₹", "", regex=False)
    .str.replace("(", "", regex=False)
    .str.replace(")", "", regex=False)
    .str.strip()
)

# Convert date
df["Date"] = pd.to_datetime(
    df["Date"], errors="coerce", dayfirst=True
)

# Input features
features = [
    "Open Price",
    "High Price",
    "Low Price",
    "Prev Close",
    "Average Price",
    "Total Traded Quantity"
]

# Convert numerical columns
for col in features + ["Close Price"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Sort company-wise and date-wise
df = df.sort_values(["COMPANY", "Date"])

# Predict next day's closing price
df["Next_Close"] = df.groupby("COMPANY")["Close Price"].shift(-1)

# Remove missing values
df = df.dropna(
    subset=features + ["Next_Close", "Date"]
)

# Input and target
X = pd.get_dummies(
    df[features + ["COMPANY"]],
    columns=["COMPANY"]
)

y = df["Next_Close"]

# Split data chronologically
dates = sorted(df["Date"].unique())

split_index = int(len(dates) * 0.8)
split_index = max(1, min(split_index, len(dates) - 1))

split_date = dates[split_index]

train = df["Date"] < split_date
test = df["Date"] >= split_date

X_train = X.loc[train]
X_test = X.loc[test]

y_train = y.loc[train]
y_test = y.loc[test]

# Create Random Forest Regressor
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict stock prices
y_pred = model.predict(X_test)

# Display results
print("\nREGRESSION RESULTS")
print("------------------")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = math.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save predictions
results = df.loc[test, ["Date", "COMPANY"]].copy()

results["Actual Price"] = y_test
results["Predicted Price"] = y_pred

results.to_csv("Regression_Results.csv", index=False)

print("\nPredictions saved successfully!")

# GRAPH 1: Actual vs Predicted Price
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Closing Price")
plt.ylabel("Predicted Closing Price")
plt.title("Actual vs Predicted Stock Prices")

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.tight_layout()
plt.show()

# GRAPH 2: Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))

importance.sort_values().plot(kind="barh")

plt.title("Regression Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.tight_layout()
plt.show()

# GRAPH 3: Prediction Error
errors = y_test - y_pred

plt.figure(figsize=(8, 5))

plt.scatter(y_pred, errors)
plt.axhline(y=0, linestyle="--")

plt.title("Regression Prediction Error")
plt.xlabel("Predicted Closing Price")
plt.ylabel("Prediction Error")

plt.tight_layout()
plt.show()

print("\nAll 3 regression graphs generated!")