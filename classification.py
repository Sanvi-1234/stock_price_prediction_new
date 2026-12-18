import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load combined dataset
df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

df.columns = (
    df.columns.str.replace("₹", "", regex=False)
    .str.replace("(", "", regex=False)
    .str.replace(")", "", regex=False)
    .str.strip()
)

# Convert date
df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)

# Convert numerical columns
features = [
    "Open Price",
    "High Price",
    "Low Price",
    "Prev Close",
    "Average Price",
    "Total Traded Quantity",
    "Turnover"
]

for col in features + ["Close Price"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Sort company-wise and date-wise
df = df.sort_values(["COMPANY", "Date"])

# Find next day's closing price
df["Next_Close"] = df.groupby("COMPANY")["Close Price"].shift(-1)

# Classification target
# 1 = UP, 0 = DOWN
df["Target"] = (df["Next_Close"] > df["Close Price"]).astype(int)

# Remove missing values
df = df.dropna(subset=features + ["Target", "Date"])

# Input and output
X = pd.get_dummies(
    df[features + ["COMPANY"]],
    columns=["COMPANY"]
)

y = df["Target"]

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

# Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Results
print("\nCLASSIFICATION RESULTS")
print("----------------------")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nAccuracy:",
      round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["DOWN", "UP"],
    zero_division=0
))

# Save predictions
results = df.loc[test, ["Date", "COMPANY"]].copy()
results["Actual"] = y_test
results["Predicted"] = y_pred

results.to_csv("Classification_Results.csv", index=False)

print("\nPredictions saved successfully!")

# GRAPH 1: Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["DOWN", "UP"],
    yticklabels=["DOWN", "UP"]
)

plt.title("Classification Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# GRAPH 2: Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))
importance.sort_values().plot(kind="barh")

plt.title("Top 10 Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# GRAPH 3: Actual vs Predicted
comparison = pd.DataFrame({
    "Actual": y_test.value_counts(),
    "Predicted": pd.Series(
        y_pred, index=y_test.index
    ).value_counts()
}).fillna(0).sort_index()

comparison.plot(kind="bar", figsize=(7, 5))

plt.title("Actual vs Predicted Stock Movement")
plt.xlabel("Class (0 = DOWN, 1 = UP)")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print("\nAll 3 classification graphs generated!")