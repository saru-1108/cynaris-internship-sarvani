
import pandas as pd
import re

# Load the original dataset
df = pd.read_csv("data/p102_product_reviews.csv")

# Keep only training reviews for preprocessing and model development
train_df = df[df["split"] == "train"].copy()

print("Original training dataset shape:", train_df.shape)

# Check missing values
print("\nMissing values:")
print(train_df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:", train_df.duplicated().sum())

# Remove rows with missing review text or sentiment
train_df = train_df.dropna(subset=["review_text", "sentiment"])

# Clean review text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

train_df["cleaned_review"] = train_df["review_text"].apply(clean_text)

# Remove empty reviews after cleaning
train_df = train_df[train_df["cleaned_review"] != ""]

# Save cleaned training data
train_df.to_csv("data/cleaned_training_reviews.csv", index=False)

print("\nCleaned training dataset shape:", train_df.shape)
print("\nSentiment distribution:")
print(train_df["sentiment"].value_counts())

print("\nCleaned dataset saved successfully!")
