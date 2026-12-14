
import pandas as pd

# Load the literacy dataset
df = pd.read_csv("dataset/literacy_rate.csv")

# Display first five rows
print("FIRST FIVE ROWS")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Display column names
print("\nCOLUMN NAMES")
print(df.columns)

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())
