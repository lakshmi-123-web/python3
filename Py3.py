# 1. Import required libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# 2. Load the dataset
# Replace 'movies.csv' with your dataset file
data = pd.read_csv("movies.csv")

# Display first few rows
print("Dataset Preview:")
print(data.head())

# 3. Handle missing values
data.dropna(inplace=True)

# 4. Separate features and target
X = data[['genre', 'director', 'actors']]
y = data['rating']

# 5. Categorical feature encoding
categorical_features = ['genre', 'director', 'actors']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# 6. Build the regression model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# 7. Create pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])

# 8. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 9. Train the model
pipeline.fit(X_train, y_train)

# 10. Make predictions
y_pred = pipeline.predict(X_test)

# 11. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)

# 12. Predict rating for a new movie
new_movie = pd.DataFrame({
    'genre': ['Action|Sci-Fi'],
    'director': ['Christopher Nolan'],
    'actors': ['Leonardo DiCaprio']
})

predicted_rating = pipeline.predict(new_movie)

print("\nPredicted Rating for New Movie:", round(predicted_rating[0], 2))
