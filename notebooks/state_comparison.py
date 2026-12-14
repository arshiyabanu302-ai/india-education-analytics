
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/literacy_rate_cleaned.csv")

# Convert 2011 column into numeric values
df["2011"] = pd.to_numeric(df["2011"], errors="coerce")

# Select states for comparison
selected_states = [
    "Karnataka",
    "Kerala",
    "Tamil Nadu",
    "Maharashtra",
    "Uttar Pradesh"
]

# Filter selected states
comparison = df[
    df["State/ UTs"].isin(selected_states)
].dropna(subset=["2011"]).copy()

# Sort by literacy rate
comparison = comparison.sort_values(
    by="2011", ascending=False
)

# Display comparison
print("STATE-WISE LITERACY COMPARISON (2011)")
print(comparison[["State/ UTs", "2011"]].to_string(index=False))

# Create bar chart
plt.figure(figsize=(10, 6))

plt.bar(
    comparison["State/ UTs"],
    comparison["2011"]
)

plt.title("Literacy Rate Comparison Across States (2011)")
plt.xlabel("States")
plt.ylabel("Literacy Rate (%)")

plt.xticks(rotation=30)
plt.tight_layout()

# Save chart
plt.savefig("visualizations/state_comparison.png")

plt.show()

# Save comparison table
comparison[["State/ UTs", "2011"]].to_csv(
    "dataset/state_comparison.csv",
    index=False
)

print("\nState comparison completed successfully!")
