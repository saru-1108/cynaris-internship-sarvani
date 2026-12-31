
import pandas as pd
import numpy as np

df = pd.read_csv("data/p102_product_reviews.csv")

df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")

df["review_length"] = df["review_text"].fillna("").str.len()

df["review_month"] = df["review_date"].dt.month

df["rating_group"] = pd.cut(
    df["rating"],
    bins=[0, 2, 3, 5],
    labels=["Low", "Medium", "High"]
)

print("Original Dataset Shape:", df.shape)

print("\nNew Features Created:")
print(df[[
    "review_text",
    "review_date",
    "rating",
    "review_length",
    "review_month",
    "rating_group"
]].head(10))

print("\nReview Length Summary:")
print(df["review_length"].describe())

print("\nRating Group Distribution:")
print(df["rating_group"].value_counts())

print("\nReview Month Distribution:")
print(df["review_month"].value_counts().sort_index())

df.to_csv("data/feature_engineered_reviews.csv", index=False)

print("\nFeature-engineered dataset saved successfully!")
