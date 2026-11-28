
import pandas as pd
import joblib
import json
import os

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load testing data
test = pd.read_csv("data/processed/test.csv")

X_test = test.drop("price", axis=1)
y_test = test["price"]

# Load trained models
models = {
    "Linear Regression": joblib.load(
        "models/linear_regression.pkl"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    )
}

results = {}

# Evaluate each model
for name, model in models.items():

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

    print(f"\n{name}")
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2:", r2)

# Save evaluation results
os.makedirs("reports", exist_ok=True)

with open("reports/metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nEvaluation results saved successfully!")
