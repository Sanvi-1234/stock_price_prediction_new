import pandas as pd

# Load combined dataset
df = pd.read_csv("NSE_Stock_Raw_Combined.csv")

# Check dataset information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Check data types
print("\nData Types:")
print(df.dtypes)