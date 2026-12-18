
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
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

X = df[features].copy()
y = df[target].copy()

# Replace missing feature values with median
X = X.fillna(X.median())

print("\nDataset Shape:", X.shape)


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 5. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 6. LWR ALGORITHM
# ==========================================

def locally_weighted_regression(
    X_train,
    y_train,
    X_test,
    tau=1.0,
    batch_size=128
):

    predictions = []

    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)

    for start in range(0, len(X_test), batch_size):

        X_batch = X_test[start:start + batch_size]

        # Calculate squared distances
        distances = np.sum(
            (X_train[None, :, :] - X_batch[:, None, :]) ** 2,
            axis=2
        )

        # Calculate Gaussian weights
        weights = np.exp(
            -distances / (2 * tau ** 2)
        )

        batch_predictions = []

        for i in range(len(X_batch)):

            W = weights[i]

            # Weighted least squares with intercept
            X_design = np.column_stack([
                np.ones(len(X_train)),
                X_train
            ])

            weighted_X = X_design * np.sqrt(W[:, None])
            weighted_y = y_train * np.sqrt(W)

            # Ridge stabilization
            penalty = np.eye(X_design.shape[1]) * 1e-8
            penalty[0, 0] = 0

            beta = np.linalg.solve(
                weighted_X.T @ weighted_X + penalty,
                weighted_X.T @ weighted_y
            )

            x_query = np.append(1, X_batch[i])

            prediction = x_query @ beta

            batch_predictions.append(prediction)

        predictions.extend(batch_predictions)

    return np.array(predictions)


# ==========================================
# 7. APPLY LWR MODEL
# ==========================================

y_pred = locally_weighted_regression(
    X_train_scaled,
    y_train.values,
    X_test_scaled,
    tau=1.0
)

print("\nLWR Model Training Completed!")


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n================================")
print(" LWR MODEL RESULTS")
print("================================")

print("Mean Absolute Error:", round(mae, 4))
print("Mean Squared Error:", round(mse, 4))
print("Root Mean Squared Error:", round(rmse, 4))
print("R2 Score:", round(r2, 4))


# ==========================================
# 9. GRAPH 1: ACTUAL VS PREDICTED
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.6,
    color="blue"
)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.title("LWR: Actual vs Predicted Closing Prices")
plt.xlabel("Actual Close Price")
plt.ylabel("Predicted Close Price")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 10. GRAPH 2: PREDICTION COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

comparison = comparison.reset_index(drop=True)

plt.figure(figsize=(12, 6))

plt.plot(
    comparison.index,
    comparison["Actual"],
    label="Actual Price",
    color="blue"
)

plt.plot(
    comparison.index,
    comparison["Predicted"],
    label="Predicted Price",
    color="red",
    linestyle="--"
)

plt.title("LWR: Actual vs Predicted Price Comparison")
plt.xlabel("Test Record")
plt.ylabel("Close Price")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 11. GRAPH 3: RESIDUAL PLOT
# ==========================================

residuals = y_test.values - y_pred

plt.figure(figsize=(9, 5))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.6,
    color="purple"
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("LWR Residual Plot")
plt.xlabel("Predicted Close Price")
plt.ylabel("Residuals")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 12. GRAPH 4: RESIDUAL DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    residuals,
    bins=30,
    kde=True,
    color="orange"
)

plt.title("LWR Residual Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# ==========================================
# 13. GRAPH 5: ERROR METRICS
# ==========================================

metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE"],
    "Value": [mae, mse, rmse]
})

plt.figure(figsize=(8, 5))

sns.barplot(
    data=metrics,
    x="Metric",
    y="Value",
    color="teal"
)

plt.title("LWR Error Evaluation")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Error Value")
plt.tight_layout()
plt.show()


# ==========================================
# 14. SAVE RESULTS
# ==========================================

results = df.loc[X_test.index].copy()

results["Actual Close Price"] = y_test
results["Predicted Close Price"] = y_pred
results["Prediction Error"] = (
    y_test.values - y_pred
)

results.to_csv(
    "LWR_Stock_Results.csv",
    index=False
)


# ==========================================
# 15. FINAL OUTPUT
# ==========================================

print("\n================================")
print(" LWR ANALYSIS COMPLETED")
print("================================")

print("\nTotal Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nMAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

print("\nResults Saved:")
print("LWR_Stock_Results.csv")

print("\nAll 5 Graphs Generated Successfully!")
