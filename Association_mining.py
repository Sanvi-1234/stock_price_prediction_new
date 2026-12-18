
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from mlxtend.frequent_patterns import apriori, association_rules

# Load dataset
df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

# Remove unwanted spaces from column names
df.columns = df.columns.str.strip()

print("Available columns:")
print(df.columns.tolist())

# Select features for association mining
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
        df[col].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False),
        errors="coerce"
    )

# Remove rows with missing values
data = df[features].dropna().copy()

# Convert numerical values into categorical groups
# using quantile-based discretization

for col in features:
    data[col] = pd.qcut(
        data[col],
        q=3,
        labels=["Low", "Medium", "High"],
        duplicates="drop"
    )

# Convert categorical columns into transaction items
transactions = pd.get_dummies(
    data,
    prefix=features,
    dtype=bool
)

# Generate frequent itemsets using Apriori
frequent_itemsets = apriori(
    transactions,
    min_support=0.05,
    use_colnames=True
)

# Sort frequent itemsets by support
frequent_itemsets = frequent_itemsets.sort_values(
    by="support",
    ascending=False
)

print("\nFrequent Itemsets:")
print(frequent_itemsets)

# Generate association rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.5
)

# Sort rules by confidence
rules = rules.sort_values(
    by="confidence",
    ascending=False
)

# Display association rules
print("\nAssociation Rules:")

if not rules.empty:
    print(
        rules[
            ["antecedents", "consequents",
             "support", "confidence", "lift"]
        ].to_string(index=False)
    )
else:
    print("No association rules found. Try adjusting thresholds.")

# Graph 1: Frequent itemsets
plt.figure(figsize=(10, 5))

top_items = frequent_itemsets.head(10).copy()
top_items["Itemsets"] = top_items["itemsets"].apply(
    lambda x: ", ".join(map(str, x))
)

sns.barplot(
    data=top_items,
    x="support",
    y="Itemsets"
)

plt.title("Top 10 Frequent Itemsets")
plt.xlabel("Support")
plt.ylabel("Itemsets")
plt.tight_layout()
plt.show()

# Graph 2: Support vs Confidence
if not rules.empty:
    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=rules,
        x="support",
        y="confidence",
        size="lift",
        hue="lift",
        palette="viridis",
        sizes=(40, 250)
    )

    plt.title("Association Rules: Support vs Confidence")
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.tight_layout()
    plt.show()

# Graph 3: Lift distribution
if not rules.empty:
    plt.figure(figsize=(8, 5))

    sns.histplot(
        rules["lift"],
        bins=20,
        kde=True
    )

    plt.title("Distribution of Lift Values")
    plt.xlabel("Lift")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Save results
frequent_itemsets.to_csv(
    "frequent_itemsets.csv",
    index=False
)

rules.to_csv(
    "association_rules_results.csv",
    index=False
)

print("\nAssociation Mining Completed Successfully!")

print("\nTotal Frequent Itemsets:",
      len(frequent_itemsets))

print("Total Association Rules:",
      len(rules))

print("\nResults saved successfully!")
