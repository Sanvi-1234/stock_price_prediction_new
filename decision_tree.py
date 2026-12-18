
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.impute import SimpleImputer

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

# Remove unwanted spaces from column names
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

# Remove invalid target values
df = df.dropna(subset=[target]).copy()

# Replace infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)


# ==========================================
# 4. CREATE TARGET CLASSES
# ==========================================

# Divide closing prices into Low, Medium and High

df["Price Category"] = pd.qcut(
    df[target],
    q=3,
    labels=["Low", "Medium", "High"],
    duplicates="drop"
)

# Remove rows without a valid category
df = df.dropna(subset=["Price Category"]).copy()

print("\nTarget Class Distribution:")
print(df["Price Category"].value_counts())


# ==========================================
# 5. PREPARE INPUT AND OUTPUT
# ==========================================

X = df[features].copy()
y = df["Price Category"].copy()

# Handle missing values
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(
    imputer.fit_transform(X),
    columns=features,
    index=df.index
)


# ==========================================
# 6. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 7. FEATURE SCALING
# ==========================================

# Decision trees do not require scaling,
# but scaling is included for consistency.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 8. TRAIN DECISION TREE MODEL
# ==========================================

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model.fit(X_train_scaled, y_train)


# ==========================================
# 9. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test_scaled)


# ==========================================
# 10. MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(" DECISION TREE MODEL RESULTS")
print("================================")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Low", "Medium", "High"]
)

print(cm)


# ==========================================
# 11. GRAPH 1: DECISION TREE VISUALIZATION
# ==========================================

plt.figure(figsize=(22, 12))

plot_tree(
    model,
    feature_names=features,
    class_names=[str(c) for c in model.classes_],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Classification")
plt.tight_layout()
plt.show()


# ==========================================
# 12. GRAPH 2: CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Low", "Medium", "High"],
    yticklabels=["Low", "Medium", "High"]
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.show()


# ==========================================
# 13. GRAPH 3: FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature",
    color="teal"
)

plt.title("Decision Tree Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.show()


# ==========================================
# 14. GRAPH 4: ACTUAL VS PREDICTED
# ==========================================

comparison = pd.DataFrame({
    "Actual": y_test.astype(str),
    "Predicted": y_pred.astype(str)
})

comparison_counts = pd.crosstab(
    comparison["Actual"],
    comparison["Predicted"]
)

comparison_counts = comparison_counts.reindex(
    index=["Low", "Medium", "High"],
    columns=["Low", "Medium", "High"],
    fill_value=0
)

comparison_counts.plot(
    kind="bar",
    figsize=(9, 6),
    color=["steelblue", "orange", "seagreen"]
)

plt.title("Actual vs Predicted Stock Price Categories")
plt.xlabel("Actual Category")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.legend(title="Predicted Category")
plt.tight_layout()
plt.show()


# ==========================================
# 15. SAVE PREDICTIONS
# ==========================================

results = df.loc[X_test.index].copy()

results["Actual Category"] = y_test
results["Predicted Category"] = y_pred

results.to_csv(
    "decision_tree_results.csv",
    index=False
)

importance.to_csv(
    "decision_tree_feature_importance.csv",
    index=False
)


# ==========================================
# 16. FINAL OUTPUT
# ==========================================

print("\n================================")
print(" DECISION TREE COMPLETED")
print("================================")

print("\nTotal Records:", len(df))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nFeature Importance:")
print(importance.to_string(index=False))

print("\nFiles Saved Successfully:")
print("1. decision_tree_results.csv")
print("2. decision_tree_feature_importance.csv")

print("\nAll 4 Graphs Generated Successfully!")
