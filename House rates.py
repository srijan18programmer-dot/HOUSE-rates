import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset and show first rows
data = pd.read_csv("house_data.csv")
data = data.dropna()
print(data.head())

# Define features and target
X = data[['area', 'bedrooms', 'bathrooms']]   # Features
y = data['price']                             # Target
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on test set
y_pred = model.predict(X_test)

# Evaluate model performance
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Make a prediction for a new house
area = 2000
bedrooms = 3
bathrooms = 2

predicted_price = model.predict([[area, bedrooms, bathrooms]])
print("Predicted House Price:", predicted_price)
