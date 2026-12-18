
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load preprocessed dataset
df = pd.read_csv("NSE_Stock_Preprocessed.csv")

# 2. Clean column names
df.columns = df.columns.str.strip()

# 3. Convert date into datetime format
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# 4. Convert numerical columns
numeric_columns = [
    "Prev Close",
    "Open Price",
    "High Price",
    "Low Price",
    "Last Price",
    "Close Price",
    "Average Price",
    "Total Traded Quantity",
    "Turnover ₹",
    "No. of Trades",
    "Deliverable Qty",
    "% Dly Qt to Traded Qty"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 5. Sort data company-wise by date
df = df.sort_values(["COMPANY", "Date"])

# 6. Create target variable
# 1 = Price increases next day
# 0 = Price decreases or remains same

df["Next_Close"] = (
    df.groupby("COMPANY")["Close Price"].shift(-1)
)

df["Target"] = (
    df["Next_Close"] > df["Close Price"]
).astype(int)

# Remove last record of each company
df = df.dropna(
    subset=["Next_Close", "Date", "Close Price"]
).copy()

# 7. Select input features
features = numeric_columns.copy()

# Add categorical features
categorical_columns = ["COMPANY", "Series"]

X = df[features + categorical_columns].copy()
y = df["Target"]

# 8. Convert categorical values into numerical values
X = pd.get_dummies(
    X,
    columns=categorical_columns,
    dtype=int
)

# 9. Handle missing values
X = X.fillna(X.median())

# 10. Split data chronologically
unique_dates = sorted(df["Date"].unique())

split_index = int(len(unique_dates) * 0.8)

if split_index <= 0 or split_index >= len(unique_dates):
    raise ValueError("Insufficient dates for train-test split.")

split_date = unique_dates[split_index]

train_mask = df["Date"] < split_date
test_mask = df["Date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# 11. Create Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# 12. Train the model
model.fit(X_train, y_train)

# 13. Predict stock movement
y_pred = model.predict(X_test)

# 14. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nRANDOM FOREST CLASSIFICATION RESULTS")
print("-------------------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Down", "Up"],
        zero_division=0
    )
)

# 15. Graph 1: Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Down", "Up"],
    yticklabels=["Down", "Up"]
)

plt.title("Random Forest Classification - Confusion Matrix")
plt.xlabel("Predicted Stock Movement")
plt.ylabel("Actual Stock Movement")

plt.tight_layout()
plt.show()

# 16. Graph 2: Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))

importance.sort_values().plot(
    kind="barh",
    figsize=(9, 5)
)

plt.title("Top 10 Important Features")
plt.xlabel("Feature Importance Score")
plt.ylabel("Stock Features")

plt.tight_layout()
plt.show()

print("\nClassification completed successfully!")
