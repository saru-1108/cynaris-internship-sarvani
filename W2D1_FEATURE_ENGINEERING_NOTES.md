# W2D1 – Feature Engineering & Encoding

## 1. Learning Objective

Learn how to convert categorical data into numerical values, scale numerical features, and select useful features for machine learning.

## 2. Encoding Techniques

### LabelEncoder

- Converts categories into numerical labels.
- Example: Negative = 0, Neutral = 1, Positive = 2.
- Useful for encoding target labels.
- Limitation: Numbers may imply an order that does not exist.

### OneHotEncoder

- Creates separate binary columns for each category.
- Useful for categories without a natural order.
- Limitation: Can create many columns when there are many categories.

### OrdinalEncoder

- Converts categories into numbers based on a meaningful order.
- Example: Low = 0, Medium = 1, High = 2.
- Useful for ordered categories.

## 3. Feature Scaling

### StandardScaler

- Scales data using mean and standard deviation.
- Mean becomes approximately 0.
- Standard deviation becomes approximately 1.
- Sensitive to outliers.

### MinMaxScaler

- Scales values into a fixed range, usually 0 to 1.
- Sensitive to extreme values.

### RobustScaler

- Uses median and interquartile range (IQR).
- Less affected by outliers.

## 4. Scaling Comparison

Test data: [20, 25, 30, 35, 40, 45, 50, 200]

- StandardScaler: Centres values around zero.
- MinMaxScaler: Converts values into the 0–1 range.
- RobustScaler: Uses median and IQR, reducing the influence of outliers.

## 5. Feature Selection – SelectKBest

Used SelectKBest with f_regression to identify the top 3 features related to final exam scores.

### Feature Scores

| Feature     |   Score |
| ----------- | ------: |
| Midterm     | 2330.35 |
| Assignments | 1132.81 |
| Study hours |  962.67 |
| Attendance  |  876.49 |
| Age         |    2.63 |

### Selected Features

1. Midterm
2. Assignments
3. Study hours

Observation: Midterm had the strongest individual linear relationship with final scores in the sample dataset. Age had the weakest relationship.

## 6. Key Learnings

- Encoding converts categorical data into numerical representations.
- Scaling helps numerical features use comparable scales.
- RobustScaler is useful when data contains outliers.
- SelectKBest helps identify useful features for machine learning.
- Feature selection and scaling should be fitted using training
