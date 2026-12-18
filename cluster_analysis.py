import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

# Remove unwanted spaces from column names
df.columns = df.columns.str.strip()

print("Available column names:")
for col in df.columns:
    print(repr(col))

# Input features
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

# Convert columns into numeric values
for col in features:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False)
                         .str.replace("₹", "", regex=False),
        errors="coerce"
    )

# Handle missing values
X = df[features].copy()
X = X.fillna(X.median())

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertia = []

for k in range(2, 9):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

# Graph 1: Elbow method
plt.figure(figsize=(8, 5))
plt.plot(range(2, 9), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.grid()
plt.show()

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

# Graph 2: Stock price clusters
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Open Price"],
    df["Close Price"],
    c=df["Cluster"],
    cmap="viridis",
    alpha=0.5
)
plt.title("Stock Price Clustering")
plt.xlabel("Open Price")
plt.ylabel("Close Price")
plt.colorbar(label="Cluster")
plt.show()

# Graph 3: Company-wise cluster distribution
company_clusters = pd.crosstab(
    df["COMPANY"],
    df["Cluster"]
)

company_clusters.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Company-wise Cluster Distribution")
plt.xlabel("Company")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Save results
df.to_csv("cluster_analysis_results.csv", index=False)

print("Cluster Analysis Completed Successfully!")
print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

print("\nCompany-wise Cluster Distribution:")
print(company_clusters)

print("\nResults saved successfully!")