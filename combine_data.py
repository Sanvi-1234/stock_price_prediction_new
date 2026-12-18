import pandas as pd
import glob
import os

# Folder containing original NSE CSV files
folder_path = "Raw_Dataset"

# Find all CSV files
files = glob.glob(os.path.join(folder_path, "*.csv"))

# Store individual company datasets
dataframes = []

for file in files:

    df = pd.read_csv(file)

    # Add company name from filename
    company = os.path.splitext(os.path.basename(file))[0]
    df["COMPANY"] = company

    dataframes.append(df)

# Combine all company datasets
combined_data = pd.concat(dataframes, ignore_index=True)

# Save combined dataset
combined_data.to_csv(
    "NSE_Stock_Raw_Combined.csv",
    index=False
)

# Display results
print("Dataset combined successfully!")
print("Total records:", len(combined_data))
print("Total columns:", len(combined_data.columns))
print("Companies:", combined_data["COMPANY"].nunique())