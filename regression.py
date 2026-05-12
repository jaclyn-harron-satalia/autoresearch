import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# Load the dataset
try:
    df = pd.read_csv('data/bav_long_dataset.csv')
except FileNotFoundError:
    print("Error: 'data/bav_long_dataset.csv' not found.")
    print("Please make sure your data is in the 'data' directory and named correctly.")
    exit()

# Define features (X) and target (y)
features = ['year', 'category', 'audience', 'country', 'metric_name', 'brand']
target = 'score'

X = df[features]
y = df[target]

# Identify categorical features for one-hot encoding
categorical_features = features

# Create a column transformer for one-hot encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Create the regression pipeline with a RandomForestRegressor
model = Pipeline(steps=[('preprocessor', preprocessor),
                      ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Regression Model Evaluation:")
print(f"  Mean Absolute Error (MAE): {mae:.4f}")
print(f"  R-squared (R²): {r2:.4f}")
