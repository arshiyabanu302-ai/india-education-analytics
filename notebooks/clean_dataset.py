
import pandas as pd

# STEP 1: Load dataset
df = pd.read_csv("dataset/literacy_rate.csv")

print("Original Dataset Shape:")
print(df.shape)

# STEP 2: Clean column names
df.columns = df.columns.str.strip()

# STEP 3: Clean state names
df["State/ UTs"] = df["State/ UTs"].astype(str).str.strip()

# STEP 4: Convert literacy columns into numeric values
year_columns = ["1951", "1961", "1971", "1981", "1991", "2001", "2011"]

for col in year_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# STEP 5: Remove duplicate states
df = df.drop_duplicates(subset=["State/ UTs"])

# STEP 6: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 7: Save cleaned dataset
df.to_csv("dataset/literacy_rate_cleaned.csv", index=False)

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nCleaned dataset saved successfully!")
