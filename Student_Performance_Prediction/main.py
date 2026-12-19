import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# Step 2: Load dataset
data = pd.read_csv("student_data.csv")

print("Original Dataset:")
print(data.head())


# Step 3: Data Preprocessing

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Rows:")
print(data.duplicated().sum())

# Remove missing values
data = data.dropna()

print("\nCleaned Dataset:")
print(data.head())


# Step 4: Feature Selection

features = [
    'Hours_Studied',
    'Sleep_Hours',
    'Attendance',
    'Previous_Score'
]

target = 'Exam_Score'

X = data[features]

y = data[target]

print("\nIndependent Variables (X):")
print(X)

print("\nDependent Variable (y):")
print(y)


print("X Shape:", X.shape)
print("y Shape:", y.shape)


# Step 5: Model Training

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# Display dataset shapes
print("Training Input Shape:", X_train.shape)
print("Testing Input Shape:", X_test.shape)

print("Training Output Shape:", y_train.shape)
print("Testing Output Shape:", y_test.shape)

# Step 6: Model Evaluation

# Predict exam scores
y_pred = model.predict(X_test)

# Display actual and predicted values
print("\nActual Scores:")
print(y_test.values)

print("\nPredicted Scores:")
print(y_pred)

# Calculate MSE
mse = mean_squared_error(y_test, y_pred)

# Calculate RMSE
rmse = np.sqrt(mse)

# Calculate R2
r2 = r2_score(y_test, y_pred)

# Display evaluation metrics
print("\nModel Evaluation Results")

print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R-squared:", r2)

# Step 7: Prediction

# New student information
new_student = pd.DataFrame({
    'Hours_Studied': [7],
    'Sleep_Hours': [8],
    'Attendance': [90],
    'Previous_Score': [80]
})

# Predict exam score
predicted_score = model.predict(new_student)

print("\nNew Student Prediction:")
print("Predicted Exam Score:", predicted_score[0])




# Actual vs Predicted Graph

plt.figure(figsize=(10, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red',
    linestyle='--'
)

plt.title('Actual vs Predicted Exam Scores')
plt.xlabel('Actual Exam Scores')
plt.ylabel('Predicted Exam Scores')

plt.grid()
plt.show()

