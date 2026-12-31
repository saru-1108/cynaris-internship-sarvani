
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load original dataset
df = pd.read_csv("data/p102_product_reviews.csv")

# Separate training and holdout data
train_df = df[df["split"] == "train"].copy()
holdout_df = df[df["split"] == "holdout"].copy()

# Prepare text and sentiment labels
X_train = train_df["review_text"].fillna("")
y_train = train_df["sentiment"]

X_test = holdout_df["review_text"].fillna("")
y_test = holdout_df["sentiment"]

# Convert text into numerical features
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Predict holdout reviews
y_pred = model.predict(X_test_tfidf)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Baseline Model: TF-IDF + Logistic Regression")
print("---------------------------------------------")
print(f"Holdout Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["negative", "neutral", "positive"]
))
