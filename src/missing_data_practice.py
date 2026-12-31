
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

# Set random seed for reproducible results
np.random.seed(42)

# Create a sample dataset
n = 100

df = pd.DataFrame({
    'age': np.random.randint(18, 60, n).astype(float),
    'income': np.random.normal(50000, 15000, n).round(0),
    'score': np.random.uniform(0, 100, n).round(1),
    'category': np.random.choice(['A', 'B', 'C'], n)
})

# Introduce missing values
df.loc[np.random.choice(n, 15, replace=False), 'age'] = np.nan
df.loc[np.random.choice(n, 30, replace=False), 'income'] = np.nan
df.loc[np.random.choice(n, 5, replace=False), 'category'] = np.nan

# Step 1: Check missing values
print("=== Missing Value Report ===")

missing = df.isnull().sum()
percentage = (df.isnull().mean() * 100).round(1)

print(pd.DataFrame({
    'Missing Count': missing,
    'Missing Percentage': percentage
}))

# Step 2: Add missing indicators
for col in ['age', 'income']:
    df[f'{col}_missing'] = df[col].isnull().astype(int)

# Step 3: Fill age using median
age_median = df['age'].median()
df['age'] = df['age'].fillna(age_median)

# Step 4: Fill category using mode
category_mode = df['category'].mode()[0]
df['category'] = df['category'].fillna(category_mode)

# Step 5: Fill income using KNN Imputer
knn = KNNImputer(n_neighbors=5)

numeric_columns = ['age', 'income', 'score']

df[numeric_columns] = knn.fit_transform(df[numeric_columns])

# Step 6: Verify missing values
print("\n=== After Imputation ===")

print("Remaining missing values:", df.isnull().sum().sum())

print("\nFinal Dataset Shape:", df.shape)

print("\nFinal Dataset Preview:")
print(df.head())

print("\n=== Statistical Summary ===")
print(df[['age', 'income', 'score']].describe().round(1))

# Step 7: Save cleaned dataset
df.to_csv('data/missing_data_practice_cleaned.csv', index=False)

print("\nCleaned dataset saved successfully!")
