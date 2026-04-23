import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# Synthetic dataset
data = {
    'make': ['Toyota', 'Honda', 'BMW', 'Toyota', 'Honda', 'BMW', 'Toyota', 'Honda', 'BMW'],
    'model': ['Corolla', 'Civic', '3 Series', 'Camry', 'Accord', '5 Series', 'RAV4', 'CR-V', 'X5'],
    'year': [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018],
    'mileage': [80000, 60000, 50000, 70000, 80000, 30000, 20000, 15000, 10000],
    'price': [7000, 9000, 20000, 12000, 15000, 25000, 18000, 20000, 35000]
}

df = pd.DataFrame(data)
# Convert categorical variables to dummy variables
df = pd.get_dummies(df, drop_first=True)

# Split data into features and target variable
X = df.drop('price', axis=1)
y = df['price']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Initialize and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)
# Predict car prices on the test set
y_pred = model.predict(X_test)

# Calculate the mean squared error and R-squared score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared Score: {r2}")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Synthetic dataset
data = {
    'make': ['Toyota', 'Honda', 'BMW', 'Toyota', 'Honda', 'BMW', 'Toyota', 'Honda', 'BMW'],
    'model': ['Corolla', 'Civic', '3 Series', 'Camry', 'Accord', '5 Series', 'RAV4', 'CR-V', 'X5'],
    'year': [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018],
    'mileage': [80000, 60000, 50000, 70000, 80000, 30000, 20000, 15000, 10000],
    'price': [7000, 9000, 20000, 12000, 15000, 25000, 18000, 20000, 35000]
}

df = pd.DataFrame(data)

# Convert categorical variables to dummy variables
df = pd.get_dummies(df, drop_first=True)

# Split data into features and target variable
X = df.drop('price', axis=1)
y = df['price']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict car prices on the test set
y_pred = model.predict(X_test)

# Calculate the mean squared error and R-squared score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared Score: {r2}")
