import numpy as np

numbers = np.array([10, 20, 30, 40, 50])

print(numbers)
print(type(numbers))
print(numbers.shape)
print(numbers.ndim)

marks = np.array([
    [80, 85, 90],
    [75, 88, 92]
])

print("\n2D Array:")
print(marks)

print("Shape:", marks.shape)
print("Dimensions:", marks.ndim)
data = np.array([
    [[10, 20], [30, 40]],
    [[50, 60], [70, 80]]
])

print("\n3D Array:")
print(data)

print("Shape:", data.shape)
print("Dimensions:", data.ndim)
a = np.array([10, 20, 30])
b = np.array([1, 2, 3])

print("\nAddition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)
numbers = np.array([10, 20, 30])

result = numbers + 5

print("\nBroadcasting:", result)
a = np.array([[1, 2],
              [3, 4]])

b = np.array([[5, 6],
              [7, 8]])

result = np.dot(a, b)

print("\nMatrix Multiplication:")
print(result)

marks = np.array([70, 80, 85, 90, 95])

print("\nNumPy Statistics:")
print("Mean:", np.mean(marks))
print("Median:", np.median(marks))
print("Minimum:", np.min(marks))
print("Maximum:", np.max(marks))
print("Standard Deviation:", np.std(marks))
print("Standard Deviation:", np.std(marks))

marks_data = np.genfromtxt(
    "student_marks.csv",
    delimiter=",",
    skip_header=1,
    usecols=1
)

print("\nCSV Dataset:")
print(marks_data)

print("Average Marks:", np.mean(marks_data))
print("Highest Marks:", np.max(marks_data))
print("Lowest Marks:", np.min(marks_data))
