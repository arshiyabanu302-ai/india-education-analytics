
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/literacy_rate_cleaned.csv")

# Select years
years = ["1951", "1961", "1971", "1981",
         "1991", "2001", "2011"]

# Select five Indian states
selected_states = [
    "Karnataka",
    "Kerala",
    "Tamil Nadu",
    "Maharashtra",
    "Uttar Pradesh"
]

# Filter selected states
trend_data = df[
    df["State/ UTs"].isin(selected_states)
].copy()

# Convert data into numeric format
for year in years:
    trend_data[year] = pd.to_numeric(
        trend_data[year], errors="coerce"
    )

# Create line chart
plt.figure(figsize=(12, 6))

for _, row in trend_data.iterrows():
    plt.plot(
        years,
        row[years],
        marker="o",
        label=row["State/ UTs"]
    )

plt.title("Historical Literacy Rate Trends (1951–2011)")
plt.xlabel("Year")
plt.ylabel("Literacy Rate (%)")

plt.legend()
plt.grid(True)
plt.tight_layout()

# Save chart
plt.savefig("visualizations/literacy_trends.png")

plt.show()

print("Historical literacy analysis completed!")
print("\nStates found:")
print(trend_data["State/ UTs"].tolist())
