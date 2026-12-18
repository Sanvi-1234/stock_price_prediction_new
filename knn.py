
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

df.columns = df.columns.str.strip()

print("Available Columns:")
print(df.columns.tolist())


# ==========================================
# 2. SELECT FEATURES
# ==========================================

features = [
    "Open Price",
    "High Price",
    "Low Price",
    "Prev Close",
    "Average Price",
    "Total Traded Quantity",
    "Turnover ₹",
    "No. of Trades",
    "Deliverable Qty",
    "% Dly Qt to Traded Qty"
]

target = "Close Price"


# ==========================================
# 3. DATA CLEANING
# ==========================================

for col in features + [target]:

    df[col] = pd.to_numeric(
        df[col].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False),
        errors="coerce"
    )

df.replace([np.inf, -np.inf], np.nan, inplace=True)

df = df.dropna(subset=[target]).copy()

# Create Low, Medium, High categories
df["Price Category"] = pd.qcut(
    df[target],
    q=3,
    labels=["Low", "Medium", "High"],
    duplicates="drop"
)

df = df.dropna(subset=["Price Category"]).copy()


# ==========================================
# 4. PREPARE INPUT AND OUTPUT
# ==========================================

X = df[features].copy()
y = df["Price Category"].copy()

# Handle missing values
X = X.fillna(X.median())


# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 7. APPLY KNN CLASSIFIER
# ==========================================

knn = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean"
)

knn.fit(X_train_scaled, y_train)

print("\nKNN Model Training Completed!")


# ==========================================
# 8. MAKE PREDICTIONS
# ==========================================

y_pred = knn.predict(X_test_scaled)


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(" KNN CLASSIFICATION RESULTS")
print("================================")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 10. GRAPH: CONFUSION MATRIX
# ==========================================

labels = ["Low", "Medium", "High"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("KNN Classification - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()
plt.show()


# ==========================================
# 11. SAVE RESULTS
# ==========================================

results = df.loc[X_test.index].copy()

results["Actual Category"] = y_test
results["Predicted Category"] = y_pred

results.to_csv(
    "KNN_Stock_Results.csv",
    index=False
)


# ==========================================
# 12. FINAL OUTPUT
# ==========================================

print("\n================================")
print(" KNN ANALYSIS COMPLETED")
print("================================")

print("\nTotal Records:", len(df))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(cm)

print("\nResults Saved Successfully!")
print("File: KNN_Stock_Results.csv")

print("\nConfusion Matrix Graph Generated!")
