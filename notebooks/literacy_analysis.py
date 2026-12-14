
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/literacy_rate_cleaned.csv")

# Remove rows with missing 2011 literacy values
df = df.dropna(subset=["2011"])

# Find highest literacy rate
highest = df.loc[df["2011"].idxmax()]

print("Highest Literacy Rate:")
print(highest["State/ UTs"], highest["2011"])

# Find lowest literacy rate
lowest = df.loc[df["2011"].idxmin()]

print("\nLowest Literacy Rate:")
print(lowest["State/ UTs"], lowest["2011"])

# Calculate average literacy rate
average = df["2011"].mean()

print("\nAverage Literacy Rate:")
print(round(average, 2))

# Top 10 states
top10 = df.sort_values(
    by="2011", ascending=False
).head(10)

print("\nTop 10 States:")
print(top10[["State/ UTs", "2011"]])

# Create bar chart
plt.figure(figsize=(12, 6))

plt.bar(top10["State/ UTs"], top10["2011"])

plt.title("Top 10 States by Literacy Rate (2011)")
plt.xlabel("States / UTs")
plt.ylabel("Literacy Rate (%)")

plt.xticks(rotation=45)
plt.tight_layout()

# Save chart
plt.savefig("visualizations/top10_literacy.png")

plt.show()

print("\nChart saved successfully!")
