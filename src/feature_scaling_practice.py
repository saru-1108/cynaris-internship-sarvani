
# ============================================================
# W2D2: FEATURE SCALING AND FEATURE SELECTION
# Project: RetailSense - Product Review Sentiment Analysis
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer
)

from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    chi2,
    RFE
)

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs("data", exist_ok=True)
os.makedirs("docs", exist_ok=True)

print("\n========================================")
print("W2D2 FEATURE SCALING AND SELECTION")
print("========================================")


# ============================================================
# 2. CREATE SAMPLE NUMERICAL DATASET
# ============================================================

df = pd.DataFrame({
    "age": [22, 25, 28, 30, 35, 40, 45, 50, 55, 60],
    "income": [
        20000, 25000, 30000, 35000, 40000,
        45000, 50000, 60000, 70000, 150000
    ]
})

print("\n=== ORIGINAL DATASET ===")
print(df)

print("\n=== ORIGINAL DATA STATISTICS ===")
print(df.describe())


# ============================================================
# 3. APPLY FOUR FEATURE SCALING TECHNIQUES
# ============================================================

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
    "Normalizer": Normalizer(norm="l2")
}

scaled_results = {}

for name, scaler in scalers.items():

    scaled_values = scaler.fit_transform(df)

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=df.columns
    )

    scaled_results[name] = scaled_df

    filename = name.lower() + "_data.csv"

    scaled_df.to_csv(
        f"data/{filename}",
        index=False
    )

    print(f"\n=== {name} RESULTS ===")
    print(scaled_df.round(4))


# ============================================================
# 4. VERIFY SCALING RESULTS
# ============================================================

print("\n=== STANDARD SCALER VERIFICATION ===")

print("Mean:")
print(scaled_results["StandardScaler"].mean().round(4))

print("\nStandard deviation:")
print(
    scaled_results["StandardScaler"]
    .std(ddof=0)
    .round(4)
)

print("\n=== MINMAX SCALER VERIFICATION ===")

print("Minimum:")
print(scaled_results["MinMaxScaler"].min())

print("\nMaximum:")
print(scaled_results["MinMaxScaler"].max())

print("\n=== ROBUST SCALER VERIFICATION ===")

print("Median:")
print(scaled_results["RobustScaler"].median())

print("\n=== NORMALIZER VERIFICATION ===")

row_norms = np.linalg.norm(
    scaled_results["Normalizer"].values,
    axis=1
)

print("L2 norm of each row:")
print(np.round(row_norms, 4))


# ============================================================
# 5. COMPARE ORIGINAL AND SCALED DATA
# ============================================================

comparison_df = pd.DataFrame({
    "Original Income": df["income"],
    "StandardScaler": scaled_results["StandardScaler"]["income"],
    "MinMaxScaler": scaled_results["MinMaxScaler"]["income"],
    "RobustScaler": scaled_results["RobustScaler"]["income"],
    "Normalizer": scaled_results["Normalizer"]["income"]
})

print("\n=== INCOME SCALING COMPARISON ===")
print(comparison_df.round(4))

comparison_df.to_csv(
    "data/scaling_comparison.csv",
    index=False
)


# ============================================================
# 6. VISUALIZE FEATURE SCALING
# ============================================================

fig, axes = plt.subplots(2, 5, figsize=(20, 9))

# Original data
axes[0, 0].hist(df["age"], bins=8)
axes[0, 0].set_title("Original Age")

axes[0, 1].hist(df["income"], bins=8)
axes[0, 1].set_title("Original Income")

axes[0, 2].axis("off")
axes[0, 3].axis("off")
axes[0, 4].axis("off")

# Scaled income distributions
for index, (name, scaled_df) in enumerate(scaled_results.items()):

    axes[1, index].hist(
        scaled_df["income"],
        bins=8
    )

    axes[1, index].set_title(name)
    axes[1, index].set_xlabel("Scaled Income")
    axes[1, index].set_ylabel("Frequency")

plt.suptitle(
    "Comparison of Feature Scaling Techniques",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "docs/all_scalers_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nScaling comparison plot saved successfully!")


# ============================================================
# 7. LOAD PRODUCT REVIEW DATASET
# ============================================================

reviews = pd.read_csv("data/p102_product_reviews.csv")

train_df = reviews[
    reviews["split"] == "train"
].copy()

train_df = train_df.dropna(
    subset=["review_text", "sentiment"]
)

train_df["review_text"] = (
    train_df["review_text"]
    .astype(str)
)

X_text = train_df["review_text"]
y = train_df["sentiment"]

print("\n=== REVIEW DATASET ===")
print("Training records:", len(train_df))
print("Sentiment classes:")
print(y.value_counts())


# ============================================================
# 8. CONVERT REVIEW TEXT INTO TF-IDF FEATURES
# ============================================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=1000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(X_text)

feature_names = np.array(
    vectorizer.get_feature_names_out()
)

print("\nTF-IDF matrix shape:", X.shape)
print("Total features:", len(feature_names))


# ============================================================
# 9. SELECTKBEST USING F_CLASSIF
# ============================================================

f_selector = SelectKBest(
    score_func=f_classif,
    k=5
)

f_selector.fit(X, y)

f_scores = pd.DataFrame({
    "feature": feature_names,
    "score": f_selector.scores_
})

f_scores["score"] = f_scores["score"].fillna(0)

f_scores = f_scores.sort_values(
    by="score",
    ascending=False
)

print("\n=== TOP 10 FEATURES USING F_CLASSIF ===")
print(f_scores.head(10).to_string(index=False))

f_scores.to_csv(
    "data/f_classif_feature_scores.csv",
    index=False
)


# ============================================================
# 10. SELECTKBEST USING CHI2
# ============================================================

chi_selector = SelectKBest(
    score_func=chi2,
    k=5
)

chi_selector.fit(X, y)

chi_scores = pd.DataFrame({
    "feature": feature_names,
    "score": chi_selector.scores_
})

chi_scores = chi_scores.sort_values(
    by="score",
    ascending=False
)

print("\n=== TOP 10 FEATURES USING CHI2 ===")
print(chi_scores.head(10).to_string(index=False))

chi_scores.to_csv(
    "data/chi2_feature_scores.csv",
    index=False
)


# ============================================================
# 11. COMPARE FEATURE SELECTION RESULTS
# ============================================================

f_top_5 = f_scores.head(5)["feature"].tolist()

chi_top_5 = chi_scores.head(5)["feature"].tolist()

feature_comparison = pd.DataFrame({
    "Rank": range(1, 6),
    "f_classif": f_top_5,
    "chi2": chi_top_5
})

print("\n=== FEATURE SELECTION COMPARISON ===")
print(feature_comparison.to_string(index=False))

feature_comparison.to_csv(
    "data/feature_selection_comparison.csv",
    index=False
)


# ============================================================
# 12. RECURSIVE FEATURE ELIMINATION (RFE)
# ============================================================

# lbfgs supports multiclass Logistic Regression.
# RFE removes the least important feature repeatedly.

model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs"
)

rfe = RFE(
    estimator=model,
    n_features_to_select=5,
    step=1
)

print("\nRunning RFE. Please wait...")

rfe.fit(X, y)

rfe_results = pd.DataFrame({
    "feature": feature_names,
    "ranking": rfe.ranking_,
    "selected": rfe.support_
})

rfe_results = rfe_results.sort_values(
    by="ranking"
)

selected_features = rfe_results[
    rfe_results["selected"]
]

eliminated_features = rfe_results[
    ~rfe_results["selected"]
].sort_values(
    by="ranking",
    ascending=False
)

print("\n=== RFE SELECTED FEATURES ===")
print(selected_features.to_string(index=False))

print("\n=== RFE ELIMINATED FEATURES ===")
print(
    eliminated_features.head(20).to_string(index=False)
)

print("\nTotal selected features:", len(selected_features))
print("Total eliminated features:", len(eliminated_features))


# ============================================================
# 13. SAVE RFE RESULTS
# ============================================================

rfe_results.to_csv(
    "data/rfe_feature_rankings.csv",
    index=False
)

selected_features.to_csv(
    "data/rfe_selected_features.csv",
    index=False
)

eliminated_features.to_csv(
    "data/rfe_eliminated_features.csv",
    index=False
)


# ============================================================
# 14. VISUALIZE FEATURE SELECTION SCORES
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

f_scores.head(10).plot(
    kind="bar",
    x="feature",
    y="score",
    ax=axes[0],
    legend=False
)

axes[0].set_title(
    "Top 10 Features - f_classif"
)

axes[0].set_xlabel("Features")
axes[0].set_ylabel("F Score")
axes[0].tick_params(
    axis="x",
    rotation=45
)

chi_scores.head(10).plot(
    kind="bar",
    x="feature",
    y="score",
    ax=axes[1],
    legend=False
)

axes[1].set_title(
    "Top 10 Features - chi2"
)

axes[1].set_xlabel("Features")
axes[1].set_ylabel("Chi-square Score")
axes[1].tick_params(
    axis="x",
    rotation=45
)

plt.tight_layout()

plt.savefig(
    "docs/feature_selection_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("W2D2 PRACTICAL COMPLETED SUCCESSFULLY")
print("========================================")

print("\nScaling techniques completed:")
print("- StandardScaler")
print("- MinMaxScaler")
print("- RobustScaler")
print("- Normalizer")

print("\nFeature selection completed:")
print("- SelectKBest with f_classif")
print("- SelectKBest with chi2")
print("- Recursive Feature Elimination")

print("\nGenerated output files:")

print("\nDATA FILES:")
for filename in sorted(os.listdir("data")):
    if (
        "scaler" in filename
        or "feature" in filename
        or "normalizer" in filename
        or "rfe_" in filename
    ):
        print("-", filename)

print("\nPLOT FILES:")
print("- docs/all_scalers_comparison.png")
print("- docs/feature_selection_comparison.png")

print("\nAll tasks finished!")
