
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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
    "Close Price",
    "Average Price",
    "Total Traded Quantity",
    "Turnover ₹",
    "No. of Trades",
    "Deliverable Qty",
    "% Dly Qt to Traded Qty"
]


# ==========================================
# 3. DATA CLEANING
# ==========================================

for col in features:

    df[col] = pd.to_numeric(
        df[col].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False),
        errors="coerce"
    )

# Replace infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Select numerical features
X = df[features].copy()

# Handle missing values using median
X = X.fillna(X.median())

# Remove constant columns if any
X = X.loc[:, X.nunique() > 1]

print("\nCleaned Dataset Shape:", X.shape)


# ==========================================
# 4. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed!")


# ==========================================
# 5. APPLY PCA
# ==========================================

# Calculate all principal components
pca = PCA()

X_pca = pca.fit_transform(X_scaled)

print("\nPCA Transformation Completed!")


# ==========================================
# 6. EXPLAINED VARIANCE
# ==========================================

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(explained_variance)

variance_df = pd.DataFrame({
    "Principal Component": [
        f"PC{i+1}" for i in range(len(explained_variance))
    ],
    "Explained Variance": explained_variance,
    "Cumulative Variance": cumulative_variance
})

print("\n========== EXPLAINED VARIANCE ==========")
print(variance_df.to_string(index=False))


# ==========================================
# 7. SELECT OPTIMAL COMPONENTS
# ==========================================

# Retain 95% of the total variance

pca_optimal = PCA(
    n_components=0.95
)

X_reduced = pca_optimal.fit_transform(X_scaled)

print("\nOriginal Number of Features:", X.shape[1])

print("Reduced Number of Components:", X_reduced.shape[1])

print(
    "Retained Variance:",
    round(
        sum(pca_optimal.explained_variance_ratio_) * 100,
        2
    ),
    "%"
)


# ==========================================
# 8. GRAPH 1: EXPLAINED VARIANCE
# ==========================================

plt.figure(figsize=(9, 5))

plt.bar(
    range(1, len(explained_variance) + 1),
    explained_variance,
    color="steelblue"
)

plt.title("Explained Variance by Principal Components")
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")

plt.xticks(
    range(1, len(explained_variance) + 1)
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 9. GRAPH 2: CUMULATIVE EXPLAINED VARIANCE
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o",
    color="green"
)

plt.axhline(
    y=0.95,
    color="red",
    linestyle="--",
    label="95% Variance"
)

plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Variance")

plt.xticks(
    range(1, len(cumulative_variance) + 1)
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 10. GRAPH 3: PCA SCATTER PLOT
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    alpha=0.5,
    color="purple"
)

plt.title("PCA - First Two Principal Components")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 11. GRAPH 4: PCA FEATURE LOADINGS
# ==========================================

loadings = pd.DataFrame(
    pca.components_[:2].T,
    index=X.columns,
    columns=["PC1", "PC2"]
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    loadings,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)

plt.title("PCA Feature Loadings Heatmap")
plt.xlabel("Principal Components")
plt.ylabel("Original Features")

plt.tight_layout()
plt.show()


# ==========================================
# 12. GRAPH 5: PCA BIPLOT
# ==========================================

plt.figure(figsize=(10, 7))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    alpha=0.3,
    color="lightblue",
    label="Stock Records"
)

# Draw feature loading arrows
for i, feature in enumerate(X.columns):

    plt.arrow(
        0,
        0,
        pca.components_[0, i] * 4,
        pca.components_[1, i] * 4,
        color="red",
        alpha=0.7,
        head_width=0.15
    )

    plt.text(
        pca.components_[0, i] * 4.3,
        pca.components_[1, i] * 4.3,
        feature,
        color="darkred",
        fontsize=8
    )

plt.title("PCA Biplot")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================
# 13. SAVE PCA RESULTS
# ==========================================

pca_results = pd.DataFrame(
    X_reduced,
    columns=[
        f"PC{i+1}"
        for i in range(X_reduced.shape[1])
    ],
    index=df.index
)

pca_results["COMPANY"] = (
    df.loc[X.index, "COMPANY"].values
    if "COMPANY" in df.columns
    else "Unknown"
)

pca_results.to_csv(
    "PCA_Stock_Results.csv",
    index=False
)

variance_df.to_csv(
    "PCA_Explained_Variance.csv",
    index=False
)

loadings.to_csv(
    "PCA_Feature_Loadings.csv"
)


# ==========================================
# 14. FINAL OUTPUT
# ==========================================

print("\n===================================")
print(" PCA ANALYSIS COMPLETED SUCCESSFULLY")
print("===================================")

print("\nOriginal Features:", X.shape[1])

print("Reduced Components:", X_reduced.shape[1])

print(
    "Information Retained:",
    round(
        pca_optimal.explained_variance_ratio_.sum() * 100,
        2
    ),
    "%"
)

print("\nGenerated Files:")

print("1. PCA_Stock_Results.csv")
print("2. PCA_Explained_Variance.csv")
print("3. PCA_Feature_Loadings.csv")

print("\nAll 5 PCA Graphs Generated Successfully!")
