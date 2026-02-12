import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("AWCustomers.csv")

# Features and target (replace with actual numeric columns from your CSV)
X = data[["Age", "YearsEmployed", "CreditScore"]]  
y = data["Income"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
print("Mean Squared Error:", mse)

# Predict new customer (example)
new_customer = [[35, 10, 720]]
predicted_income = model.predict(new_customer)
print("Predicted Income for new customer:", predicted_income[0])
