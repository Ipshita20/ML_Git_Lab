# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import mean_squared_error

# # Load dataset
# data = pd.read_csv("AWCustomers.csv")

# # Features and target
# X = data[["Age", "YearsEmployed", "CreditScore"]]
# y = data["Income"]

# # Split data
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Train model without scaling (initial)
# model = LinearRegression()
# model.fit(X_train, y_train)
# predictions = model.predict(X_test)
# print("MSE without scaling:", mean_squared_error(y_test, predictions))
# # Feature Scaling
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # Train model with scaled data
# model = LinearRegression()
# model.fit(X_train_scaled, y_train)
# predictions = model.predict(X_test_scaled)
# print("MSE with feature scaling:", mean_squared_error(y_test, predictions))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("AWCustomers.csv")

# Features and target
X = data[["Age", "YearsEmployed", "CreditScore"]]
y = data["Income"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train Decision Tree model
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
print("Mean Squared Error (Decision Tree):", mse)
