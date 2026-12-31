
import pandas as pd
import matplotlib.pyplot as plt

# Load the Day 4 sample dataset
df = pd.read_csv("W1D4_sample_dataset.csv")

# Create a 2x2 dashboard
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle(
    "Week 1 Data Summary Dashboard",
    fontsize=16,
    fontweight="bold"
)

# Chart 1: Product category distribution
category_counts = df["category"].value_counts()

axes[0, 0].bar(category_counts.index, category_counts.values)
axes[0, 0].set_title("Records by Category")
axes[0, 0].set_ylabel("Number of Records")

# Chart 2: Value distribution
axes[0, 1].hist(df["value"], bins=20, edgecolor="black")
axes[0, 1].axvline(
    df["value"].mean(),
    linestyle="--",
    label=f"Mean: {df['value'].mean():.2f}"
)
axes[0, 1].set_title("Value Distribution")
axes[0, 1].set_xlabel("Value")
axes[0, 1].legend()

# Chart 3: Region breakdown
region_counts = df["region"].value_counts()

axes[1, 0].pie(
    region_counts.values,
    labels=region_counts.index,
    autopct="%1.1f%%"
)
axes[1, 0].set_title("Records by Region")

# Chart 4: Status breakdown
status_counts = df["status"].value_counts()

axes[1, 1].barh(status_counts.index, status_counts.values)
axes[1, 1].set_title("Records by Status")
axes[1, 1].set_xlabel("Number of Records")

# Adjust layout and save dashboard
plt.tight_layout()
plt.savefig("docs/week1_output.png", dpi=120, bbox_inches="tight")

print("Dashboard saved to docs/week1_output.png")
print("\nTotal records:", len(df))
print("Average value:", round(df["value"].mean(), 2))
print("Most common category:", df["category"].mode()[0])

plt.show()
