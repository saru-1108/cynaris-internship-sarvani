import pandas as pd
import os

# 1. Load the Indian Census 2011 dataset
df = pd.read_csv("data/india_census_2011.csv")

# 2. Display dataset information
print("DATASET SHAPE:", df.shape)
print("\nDATA TYPES:")
print(df.dtypes)
print("\nFIRST 10 ROWS:")
print(df.head(10))

# 3. Filter state-level population records
states = df[
    (df["Age"] == "All ages") &
    (df["Distt."] == 0) &
    (df["State"] != 0)
].copy()

print("\nSTATE-LEVEL DATA:")
print(states[["Area Name", "Total Persons"]])

# 4. Group states by population
grouped = states.groupby("Area Name")["Total Persons"].sum()
grouped = grouped.sort_values(ascending=False)

print("\nSTATE-WISE POPULATION:")
print(grouped)

# 5. Merge two DataFrames
population = pd.DataFrame({
    "State": ["Karnataka", "Tamil Nadu", "Kerala"],
    "Population": [61095297, 72147030, 33406061]
})

literacy = pd.DataFrame({
    "State": ["Karnataka", "Tamil Nadu", "Kerala"],
    "Literacy_Rate": [75.36, 80.09, 94.00]
})

merged = pd.merge(population, literacy, on="State")
print("\nMERGED DATA:")
print(merged)

# 6. Create a pivot table
pivot = states.pivot_table(
    index="Area Name",
    values=["Total Males", "Total Females"],
    aggfunc="sum"
)

print("\nMALE AND FEMALE POPULATION:")
print(pivot)

# 7. Export cleaned data
states.to_csv("data/india_states_cleaned.csv", index=False)
states.to_parquet("data/india_states_cleaned.parquet", index=False)

# 8. Compare file sizes
csv_size = os.path.getsize("data/india_states_cleaned.csv")
parquet_size = os.path.getsize("data/india_states_cleaned.parquet")

print("\nFILE SIZE COMPARISON:")
print(f"CSV: {csv_size:,} bytes")
print(f"Parquet: {parquet_size:,} bytes")

print("\nPANDAS PRACTICAL COMPLETED!")
