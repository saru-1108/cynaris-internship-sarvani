
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Create sample business dataset
np.random.seed(42)
n = 500

df = pd.DataFrame({
    "id": range(1, n + 1),
    "date": pd.date_range("2024-01-01", periods=n, freq="D"),
    "category": np.random.choice(
        ["Electronics", "Fashion", "Furniture", "Beauty"], n
    ),
    "value": np.random.normal(100, 25, n).round(2),
    "quantity": np.random.randint(1, 50, n),
    "region": np.random.choice(
        ["North", "South", "East", "West"], n
    ),
    "status": np.random.choice(
        ["active", "inactive", "pending"], n
    )
})

# 2. Inspect dataset
print("DATASET SHAPE:")
print(df.shape)

print("\nDATASET INFORMATION:")
df.info()

print("\nMISSING VALUES:")
print(df.isnull().sum())

# 3. Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# 4. Category, region and status counts
print("\nCATEGORY COUNTS:")
print(df["category"].value_counts())

print("\nREGION COUNTS:")
print(df["region"].value_counts())

print("\nSTATUS COUNTS:")
print(df["status"].value_counts())

# 5. Check duplicate rows
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

# 6. Product category bar chart
df["category"].value_counts().plot(kind="bar")
plt.title("Product Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("W1D4_category_distribution.png")
plt.show()

# 7. Numerical distribution charts
df[["value", "quantity"]].hist(figsize=(10, 5), bins=20)
plt.tight_layout()
plt.savefig("W1D4_numeric_distributions.png")
plt.show()

# 8. Correlation heatmap
corr = df[["value", "quantity"]].corr()

plt.figure(figsize=(6, 4))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr.columns)), corr.columns)
plt.yticks(range(len(corr.columns)), corr.columns)

for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}",
                 ha="center", va="center")

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("W1D4_correlation_heatmap.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")

# 9. Save dataset
df.to_csv("W1D4_sample_dataset.csv", index=False)

print("Dataset saved successfully!")
