import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

print("Step 3: Loading Data...")
df = pd.read_csv("student_data.csv")
print(df.head())

print("\nStep 4: Splitting Input & Output...")
X = df[['Hours', 'Attendance', 'PreviousMarks']]
y = df['FinalMarks']

print("Step 5: Train-Test Split...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nStep 6: Training Models...")
# Linear Regression
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

# Decision Tree (Level Up)
model_dt = DecisionTreeRegressor(random_state=42)
model_dt.fit(X_train, y_train)

print("\nStep 7: Predicting...")
predictions_lr = model_lr.predict(X_test)
predictions_dt = model_dt.predict(X_test)

print("Linear Regression Predictions:")
print(predictions_lr)

print("\nStep 8: Evaluating...")
mse_lr = mean_squared_error(y_test, predictions_lr)
mse_dt = mean_squared_error(y_test, predictions_dt)
print(f"Linear Regression MSE: {mse_lr:.2f}")
print(f"Decision Tree MSE: {mse_dt:.2f}")

print("\nStep 9: Visualizing...")
plt.figure(figsize=(12, 5))

# Plot 1: Linear Regression
plt.subplot(1, 2, 1)
plt.scatter(y_test, predictions_lr, color='blue', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted (Linear Regression)")

# Plot 2: Decision Tree
plt.subplot(1, 2, 2)
plt.scatter(y_test, predictions_dt, color='green', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted (Decision Tree)")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
print("Visualization saved as 'actual_vs_predicted.png'")
