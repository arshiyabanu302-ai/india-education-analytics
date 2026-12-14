
import json
import pandas as pd

# Load historical GeoJSON
with open("dataset/india_2011_states.geojson", "r", encoding="utf-8") as file:
    geo_data = json.load(file)

# Load literacy dataset
df = pd.read_csv("dataset/literacy_rate_cleaned.csv")

geo_states = set(
    feature["properties"]["NAME_1"]
    for feature in geo_data["features"]
)

csv_states = set(df["State/ UTs"].dropna())

print("HISTORICAL GEOJSON STATES:", len(geo_states))
print("LITERACY DATASET STATES:", len(csv_states))

print("\nGEOJSON STATES:")
for state in sorted(geo_states):
    print(state)

print("\nCSV STATES WITHOUT GEOJSON MATCH:")
for state in sorted(csv_states - geo_states):
    print(state)

print("\nGEOJSON STATES WITHOUT CSV MATCH:")
for state in sorted(geo_states - csv_states):
    print(state)
