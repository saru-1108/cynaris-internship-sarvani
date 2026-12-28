
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)
from sklearn.feature_selection import SelectKBest, f_regression

# ------------------------------------------------
# STEP 1: Create a sample dataset
# ------------------------------------------------

np.random.seed(42)
n = 100

df = pd.DataFrame({
    "study_hours": np.random.uniform(1, 10, n),
    "attendance": np.random.uniform(50, 100, n),
    "assignments": np.random.randint(1, 10, n),
    "midterm": np.random.randint(30, 100, n),
    "age": np.random.randint(19, 28, n),
    "department": np.random.choice(
        ["IT", "CSE", "ECE"], n
    ),
    "satisfaction": np.random.choice(
        ["Low", "Medium", "High"], n
    )
})

df["final_score"] = (
    df["study_hours"] * 4
    + df["midterm"] * 0.6
    + np.random.normal(0, 5, n)
).clip(0, 100)

print("ORIGINAL DATASET")
print(df.head())

# ------------------------------------------------
# STEP 2: LabelEncoder
# ------------------------------------------------

print("\nLABEL ENCODER")

label_encoder = LabelEncoder()

df["department_encoded"] = label_encoder.fit_transform(
    df["department"]
)

print(df[["department", "department_encoded"]].head())
print("Classes:", label_encoder.classes_)

# ------------------------------------------------
# STEP 3: OneHotEncoder
# ------------------------------------------------

print("\nONE HOT ENCODER")

onehot_encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

department_encoded = onehot_encoder.fit_transform(
    df[["department"]]
)

onehot_df = pd.DataFrame(
    department_encoded,
    columns=onehot_encoder.get_feature_names_out(["department"])
)

print(onehot_df.head())

# ------------------------------------------------
# STEP 4: OrdinalEncoder
# ------------------------------------------------

print("\nORDINAL ENCODER")

ordinal_encoder = OrdinalEncoder(
    categories=[["Low", "Medium", "High"]]
)

df["satisfaction_encoded"] = ordinal_encoder.fit_transform(
    df[["satisfaction"]]
)

print(df[["satisfaction", "satisfaction_encoded"]].head())

# ------------------------------------------------
# STEP 5: Feature Scaling
# ------------------------------------------------

print("\nFEATURE SCALING")

features = df[["study_hours", "attendance", "midterm"]]

standard_scaled = StandardScaler().fit_transform(features)
minmax_scaled = MinMaxScaler().fit_transform(features)
robust_scaled = RobustScaler().fit_transform(features)

print("StandardScaler:\n", standard_scaled[:5].round(2))
print("MinMaxScaler:\n", minmax_scaled[:5].round(2))
print("RobustScaler:\n", robust_scaled[:5].round(2))

# ------------------------------------------------
# STEP 6: Plot distributions before and after scaling
# ------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].hist(features["study_hours"], bins=15)
axes[0, 0].set_title("Original Study Hours")

axes[0, 1].hist(standard_scaled[:, 0], bins=15)
axes[0, 1].set_title("StandardScaler")

axes[1, 0].hist(minmax_scaled[:, 0], bins=15)
axes[1, 0].set_title("MinMaxScaler")

axes[1, 1].hist(robust_scaled[:, 0], bins=15)
axes[1, 1].set_title("RobustScaler")

plt.tight_layout()
plt.savefig("W2D1_scaling_comparison.png", dpi=120)
plt.show()

# ------------------------------------------------
# STEP 7: SelectKBest - Top 5 Features
# ------------------------------------------------

print("\nSELECT KBEST")

X = df[
    ["study_hours", "attendance", "assignments", "midterm", "age"]
]

y = df["final_score"]

selector = SelectKBest(
    score_func=f_regression,
    k=5
)

X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("Selected Top 5 Features:")
print(selected_features.tolist())

feature_scores = pd.DataFrame({
    "Feature": X.columns,
    "Score": selector.scores_
}).sort_values(by="Score", ascending=False)

print("\nFeature Scores:")
print(feature_scores.to_string(index=False))

print("\nW2D1 PRACTICAL COMPLETED!")
