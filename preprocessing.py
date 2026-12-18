
import pandas as pd

# Load original combined dataset
df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Remove duplicates
df = df.drop_duplicates()

# Convert date
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Numerical columns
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

# Convert numerical columns
for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

# Remove invalid essential records
df = df.dropna(
    subset=["Date", "Close Price", "COMPANY"]
)

# Sort company-wise by date
df = df.sort_values(["COMPANY", "Date"])

# Reset index
df = df.reset_index(drop=True)

# Save preprocessed dataset
df.to_csv("NSE_Stock_Preprocessed.csv", index=False)

print("Preprocessing completed successfully!")
print("Total records:", len(df))
print("Total companies:", df["COMPANY"].nunique())
print("Saved: NSE_Stock_Preprocessed.csv")
