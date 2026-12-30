
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("data/p102_product_reviews.csv")

train_df = df[df["split"] == "train"].copy()
holdout_df = df[df["split"] == "holdout"].copy()

# Normalise text only for duplicate comparison
train_df["comparison_text"] = (
    train_df["review_text"].fillna("").str.lower().str.strip()
)
holdout_df["comparison_text"] = (
    holdout_df["review_text"].fillna("").str.lower().str.strip()
)

# Remove training reviews that also appear in holdout
holdout_texts = set(holdout_df["comparison_text"])

train_df = train_df[
    ~train_df["comparison_text"].isin(holdout_texts)
].copy()

print("Training reviews after removing overlap:", len(train_df))
print("Holdout reviews:", len(holdout_df))

# Train model
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train = tfidf.fit_transform(train_df["review_text"].fillna(""))
X_test = tfidf.transform(holdout_df["review_text"].fillna(""))

model = LogisticRegression(max_iter=1000)
model.fit(X_train, train_df["sentiment"])

predictions = model.predict(X_test)

print("\nValidated Holdout Accuracy:",
      round(accuracy_score(holdout_df["sentiment"], predictions) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(holdout_df["sentiment"], predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(
    holdout_df["sentiment"],
    predictions,
    labels=["negative", "neutral", "positive"]
))
