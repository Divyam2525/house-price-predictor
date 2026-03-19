import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data
X, Y = fetch_california_housing(return_X_y=True)

# 2. Split data (VERY IMPORTANT)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

# 3. Create pipeline
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", RandomForestRegressor())
])

# 4. GridSearch for best k
grid = GridSearchCV(
    estimator=pipe,
    param_grid={'model__n_estimators': [50, 100],
    'model__max_depth': [None, 10, 20]},
    cv=3
)

# 5. Train model
grid.fit(X_train, y_train)

# 6. Best model
best_model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)

# 7. Predict on test data
pred = best_model.predict(X_test)

# 8. Evaluate using metrics
mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("MSE:", mse)
print("R2:", r2)

# 9. Plot results
plt.scatter(y_test, pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted")
plt.show()
